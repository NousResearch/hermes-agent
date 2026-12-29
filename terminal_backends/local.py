"""Local execution environment — spawn-per-call with session snapshot."""

import contextlib
import contextvars
import logging
import ntpath
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from agent.runtime_cwd import process_cwd
from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import current_secret_scope, current_secret_scope_home
from agent.terminal_env_provider import HostLaunch
from tools.context import acting_for_tid, is_interrupted
from agent.turn_lineage import mark_turn_child_env
from hermes_constants import get_hermes_home_override, get_process_hermes_home
from hermes_constants_scratch import subtree_touched_since, written_since
from terminal_backends.environment import BaseEnvironment, _SHELL_ENV_NAME_RE
from terminal_backends.environment_output import _pipe_stdin
from hermes_cli._subprocess_compat import agent_job_prefix, windows_hide_flags
from hermes_cli.plugins_session_env import session_env_names
from hermes_cli.process_identity import own_process_groups, release_process_groups
from gateway import systemd_scope
from gateway.status import _pid_exists
from gateway.bridged_env import BRIDGED_ENV_MARKER_PREFIX, bridged_env_digest, drop_bridge_markers
from terminal_backends.local_env_policy import (
    _ALWAYS_STRIP_FOLDED, _ALWAYS_STRIP_KEYS, _HERMES_PROVIDER_ENV_BLOCKLIST,
    _HERMES_PROVIDER_ENV_FORCE_PREFIX, _NUMBERED_SIBLING_RE, _is_always_strip, _is_op_vault_auth,
    _is_hermes_internal_secret, _is_provider_env_blocklisted, _is_terminal_first_party_env,
    _home_adapter_secret_env, _home_declared_key_env, _matches_terminal_first_party_prefix,
    _plugin_terminal_env_strip_folded, _plugin_terminal_env_strip_keys,
    _bootstrap_token_env_now, _is_withheld_credential_name, _per_call_secret_env, _profile_alias_lookups, _profile_suffixed,
    _registered_adapter_secret_env, _registry_adapter_secret_env, _secret_source_bootstrap_env,
    DASHBOARD_LAUNCH_LOGIN_ENV, DEPLOYMENT_STAMP_ENV, strip_git_repo_location_env, strip_profile_gate_env,
    strip_supervised_process_identity)
from terminal_backends.plugin_secret_env import plugin_secret_env
from terminal_backends.local_pythonpath import (
    _build_hermes_repo_root_aliases, _strip_hermes_owned_pythonpath_and_runtime_markers)
from terminal_backends.environment_session_env import (
    _DROP_CONFIRMATION_ALIASES, _secret_fd_token, _secret_gen_token, _secret_restore_token, _secret_src_token)
from terminal_backends.local_secret_handoff import SecretHandoff, profile_secret_names
from terminal_backends.remote_common import COMMAND_ENV_VAR, bash_argv, bash_env_argv
from hermes_cli._startup_fast import project_root_str
from hermes_cli.profile_env import is_global_env, is_process_home, load_env_file
from pm.lookup import one_store_lookup


_IS_WINDOWS = platform.system() == "Windows"

logger = logging.getLogger(__name__)

# --- Terminal temp-cache pruning ---
# get_temp_dir() defaults to HERMES_HOME/cache/terminal (real storage, not tmpfs), so
# stale artifacts don't vanish on reboot: the gateway housekeeping loop prunes hourly
# and a once-per-process sweep covers CLI-only installs. Retention is idle-based like
# the scratch dir: an entry goes 24h after the last write anywhere inside it.
TERMINAL_TEMP_MAX_IDLE_HOURS = 24
_terminal_temp_prune_lock = threading.Lock()
_terminal_temp_pruned_once = False
# Background artifacts come in triplets (hermes_bg_<id>.log/.pid/.exit). A live
# server's .pid never changes mtime while its .log does, so age is judged per
# GROUP (newest mtime sharing a stem) to keep pid/exit files of live sessions.
_BG_GROUP_RE = re.compile(r"^(hermes_bg_[A-Za-z0-9_-]+)\.(log|pid|exit)$")
# An ``export -p`` line's name (``declare -x NAME=...``; ``export NAME=...`` in POSIX mode).
_SNAPSHOT_EXPORT_NAME_RE = re.compile(rb"^(?:declare -[A-Za-z-]+|export) ([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)


def _default_terminal_temp_dir() -> Path | None:
    """Return HERMES_HOME/cache/terminal, or None if unresolvable."""
    try:
        from hermes_constants import get_hermes_home
        return get_hermes_home() / "cache" / "terminal"
    except Exception:
        return None


def cleanup_terminal_temp_cache(max_age_hours: float = TERMINAL_TEMP_MAX_IDLE_HOURS) -> int:
    """Delete session temp artifacts idle for *max_age_hours* (no write anywhere in a
    directory's subtree; the kwarg name is the ``cleanup_*_cache`` signature the gateway
    housekeeping loop calls every entry with); return count.
    Only the managed default dir is pruned — never a user-pointed ``terminal.temp_dir``."""
    root = _default_terminal_temp_dir()
    if root is None:
        return 0
    now = time.time()
    cutoff = now - (max_age_hours * 3600)
    try:
        entries = list(root.iterdir())
    except OSError:
        return 0

    mtimes: dict[Path, float] = {}
    group_newest: dict[str, float] = {}
    for f in entries:
        try:
            mtimes[f] = mt = f.stat().st_mtime
        except OSError:
            continue
        if m := _BG_GROUP_RE.match(f.name):
            group_newest[m.group(1)] = max(group_newest.get(m.group(1), 0.0), mt)

    def group_touched(stem: str) -> bool:
        # Re-stat every member right before each delete: the snapshot above is a candidate
        # list, and a session that writes its .log after it must keep the whole group.
        for sfx in ("log", "pid", "exit"):
            try:
                if written_since((root / f"{stem}.{sfx}").stat().st_mtime, cutoff, now):
                    return True
            except FileNotFoundError:
                continue
            except OSError:
                return True
        return False

    removed = 0
    for f in mtimes:
        m = _BG_GROUP_RE.match(f.name)
        if m:
            if written_since(group_newest[m.group(1)], cutoff, now) or group_touched(m.group(1)):
                continue
        elif subtree_touched_since(f, cutoff):
            continue
        try:
            shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink()
        except OSError:
            continue
        # rmtree ignores errors: only a path that is really gone counts as removed, and only
        # an explicit lstat proves absence (lexists() swallows OSError from lstat).
        try:
            os.lstat(f)
        except FileNotFoundError:
            removed += 1
        except OSError:
            pass
    return removed


def _prune_terminal_temp_once() -> None:
    """Best-effort prune, at most once per process (CLI-only installs)."""
    global _terminal_temp_pruned_once
    with _terminal_temp_prune_lock:
        if _terminal_temp_pruned_once:
            return
        _terminal_temp_pruned_once = True
    try:
        cleanup_terminal_temp_cache()
    except Exception as exc:
        logger.debug("Terminal temp prune failed: %s", exc)


# --- Windows / MSYS path translation ---
def _msys_to_windows_path(cwd: str) -> str:
    """``/c/Users/x`` / ``/cygdrive/c/..`` / ``/mnt/c/..`` -> native ``C:\\Users\\x`` so
    ``isdir``/``Popen(cwd=)`` find it. No-op off Windows, for empty input and for
    multi-segment POSIX paths like ``/home/x``; idempotent on native paths."""
    return msys_drive_to_windows(cwd) if _IS_WINDOWS else cwd


def msys_drive_to_windows(cwd: str) -> str:
    """Convert an MSYS drive path for a Windows target, independent of the host OS."""
    m = cwd and re.match(r'^/(?:(?:cygdrive|mnt)/)?([a-zA-Z])(/.*)?$', cwd)
    if not m:
        return cwd
    tail = (m.group(2) or "").replace('/', '\\')
    return f"{m.group(1).upper()}:{tail or chr(92)}"  # chr(92) = backslash


def _resolve_local_initial_cwd(cwd: str) -> str:
    """Resolve the initial cwd to an absolute host path. A relative ``TERMINAL_CWD``
    naming the launch directory would otherwise make the wrapper ``cd`` *inside*
    the project; anchor it once so ``Popen(cwd=)`` and the in-shell ``cd`` agree."""
    # A deleted process cwd (removed worktree) anchors at home, like _safe_getcwd: os.getcwd()
    # and os.path.abspath() raise there and the terminal would fail on every command.
    launch = process_cwd()
    current = launch or os.path.expanduser("~")
    expanded = os.path.expanduser(cwd) if cwd else current
    if _IS_WINDOWS:
        expanded = _msys_to_windows_path(expanded)
        # ntpath explicitly: with _IS_WINDOWS patched on a POSIX host,
        # os.path.isabs would reject ``C:\Users\x`` and mangle it below.
        if ntpath.isabs(expanded):
            return expanded
    if os.path.isabs(expanded):
        return expanded
    candidate = os.path.abspath(expanded) if launch else os.path.normpath(os.path.join(current, expanded))
    # Relative name matching the tail of the current dir: use the current dir.
    if not os.path.isdir(candidate):
        wanted, have = Path(expanded).parts, Path(current).parts
        if wanted and len(wanted) <= len(have) and have[-len(wanted):] == wanted:
            return current
    return candidate


def _windows_to_msys_path(cwd: str) -> str:
    """Native ``C:\\Users\\x`` -> Git Bash ``/c/Users/x`` so ``builtin cd`` resolves
    it. No-op off Windows / for non-drive paths."""
    m = _IS_WINDOWS and cwd and re.match(r'^([a-zA-Z]):[\\/]*(.*)$', cwd)
    if not m:
        return cwd
    tail = (m.group(2) or "").replace('\\', '/').lstrip('/')
    return f"/{m.group(1).lower()}/{tail}"


def _bash_safe_path(path: str) -> str:
    """*path* safe to embed in a Git Bash script: ``C:\\Users\\x`` / ``C:/Users/x``
    become ``/c/Users/x`` (MSYS argument conversion mangles ``C:/`` forms) and
    leftover backslashes are normalized so bash does not eat ``\\U``. No-op off Windows."""
    return _windows_to_msys_path(path).replace("\\", "/") if _IS_WINDOWS and path else path


def _quote_bash_path(path: str) -> str:
    """Quote *path* for safe interpolation into a Git Bash script on Windows."""
    import shlex
    return shlex.quote(_bash_safe_path(path))


_STAGED_COMMAND_VAR = "__hermes_staged_command"


def _stage_bash_command(cmd_string: str, temp_dir: str) -> tuple[str, str]:
    """Write *cmd_string* to a file in *temp_dir*; return ``(path, wrapper)`` where the short
    ``bash -c`` *wrapper* runs it with stdin, positional parameters and status intact.
    The file unlinks itself before user code runs. A file bash cannot read fails the command
    with 126 and says so: a bare ``eval "$(< file)"`` evaluated nothing and returned 0."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", delete=False,
        dir=temp_dir, prefix="hermes-command-", suffix=".sh",
    ) as script:
        try:
            quoted = _quote_bash_path(script.name)
            script.write(f"unset {_STAGED_COMMAND_VAR}; command rm -f -- {quoted}\n{cmd_string}")
        except BaseException:
            script.close()
            os.unlink(script.name)
            raise
    unreadable = shlex.quote(f"hermes: staged command {script.name} is missing or unreadable")
    wrapper = (f'if {_STAGED_COMMAND_VAR}="$(< {quoted})"; then eval "${_STAGED_COMMAND_VAR}"; '
               f"else printf '%s\\n' {unreadable} >&2; (exit 126); fi")
    return script.name, wrapper


def _cwd_usable(path: str) -> bool:
    """True when *path* is a directory this process can actually chdir into
    (``isdir`` alone passes ``/root`` for a non-root user; ``Popen(cwd=)`` then dies)."""
    return os.path.isdir(path) and os.access(path, os.X_OK)


def _resolve_safe_cwd(cwd: str) -> str:
    """``cwd`` if enterable, else the nearest usable ancestor, else
    ``tempfile.gettempdir()``. MSYS paths are normalized first on Windows so a valid
    ``pwd -P`` result is not rejected. Lets ``_run_bash`` recover from a deleted or
    inaccessible cwd instead of ``Popen`` raising and wedging every later call.

    Used by ``_run_bash`` to recover when the configured cwd is gone — most commonly because a previous tool
    call deleted its own working directory (issue #17558) — or inaccessible to this user, e.g. ``/root``
    leaking from a root-launched CLI session into a non-root gateway's cron jobs (issue #65583). Without
    this guard, ``subprocess.Popen(..., cwd=...)`` raises ``FileNotFoundError``/``PermissionError`` before
    bash starts, wedging every subsequent terminal call until the gateway restarts.
    """
    cwd = _msys_to_windows_path(cwd)
    if cwd and _cwd_usable(cwd):
        return cwd
    if cwd and os.path.isdir(cwd):
        logger.warning(
            "Configured terminal cwd %r exists but is not accessible to "
            "this user (uid=%s) — falling back to the nearest usable "
            "directory. If this is a gateway/cron process, check for "
            "root-owned paths leaking into terminal.cwd / TERMINAL_CWD "
            "(#65583).",
            cwd, getattr(os, "getuid", lambda: "?")())
    parent = os.path.dirname(cwd) if cwd else ""
    while parent and not _cwd_usable(parent):
        next_parent = os.path.dirname(parent)
        if next_parent == parent:
            return tempfile.gettempdir()  # filesystem root itself is unusable
        parent = next_parent
    return parent or tempfile.gettempdir()


# --- Child-process environment construction ---
def _apply_profile_home(env: dict) -> None:
    """Bridge the context-local HERMES_HOME override, then the subprocess HOME contract."""
    from hermes_constants import apply_subprocess_home_env, get_hermes_home_override
    try:
        if value := get_hermes_home_override():
            env["HERMES_HOME"] = value
    except Exception:
        pass
    apply_subprocess_home_env(env)


def _inject_session_context_env(env: dict) -> None:
    """Bridge gateway session ContextVars (HERMES_SESSION_*) into a child env.
    Cross-session leak guard: the vars' last-writer-wins ``os.environ`` mirror may
    belong to another turn on a concurrent multi-session host, so once the session
    context is engaged ContextVars are authoritative — a bound value (incl. "") wins
    and an _UNSET var is STRIPPED, not inherited. An unengaged CLI keeps the mirror.
    Then the plugins' values for the child's own session (``ctx.register_session_env``), minus
    every name :func:`_scrub_credentials` strips (Tier 1, incl. backend ``strip_env_keys``, and
    Tier 2), so a value never puts back a credential the scrub removed; ``None`` unsets a name."""
    try:
        from gateway.session_context import (
            _UNSET, _VAR_MAP, _bound_session_value, desktop_answers_turn, session_context_engaged)
    except Exception:
        return
    _engaged = session_context_engaged()
    for var_name in _VAR_MAP:
        value = _bound_session_value(var_name)
        if value is not _UNSET:
            env[var_name] = "" if value is None else str(value)
        elif _engaged:
            env.pop(var_name, None)
    # Where THIS turn's reply is read (never the session's own fact), so ``hermes config set`` can offer the
    # switch the app draws. Dropped otherwise: a nested Hermes must not inherit its launcher's answer, and
    # a subagent's words go to its parent, not to the app.
    from agent.delegation_context import is_delegated_child_context  # health: allow PLC0415 -- same lazy seam as session_context above
    env.pop("HERMES_SESSION_REPLY_SURFACE", None)
    if desktop_answers_turn() and not is_delegated_child_context():
        env["HERMES_SESSION_REPLY_SURFACE"] = "desktop"
    from hermes_cli.plugins_session_env import resolve_session_env
    if plugin_env := resolve_session_env(env.get("HERMES_SESSION_ID", "")):
        for name, value in _scrub_credentials(plugin_env, inherit_credentials=False).items():
            if value is None:
                env.pop(name, None)
            else:
                env[name] = value


def _filter_secret_env(
    items: Mapping[str, str], out: dict, *, unwrap_force: bool,
    plugin_strip: frozenset = frozenset()) -> None:
    """Copy *items* into *out*, dropping Hermes-managed secrets. ``_HERMES_FORCE_<NAME>``
    unwraps to ``NAME`` when ``unwrap_force`` (caller extras / terminal env), else is
    dropped. Blocklisted names survive only via env_passthrough registration or as
    context-entitled first-party ``BUZZ_*`` vars; the latter are used directly, never
    scope-resolved (UnscopedSecretError under multiplex)."""
    try:
        from terminal_backends.env_passthrough import is_env_passthrough, resolve_passthrough_value
    except Exception:
        is_env_passthrough, resolve_passthrough_value = (lambda _: False), (lambda _n, fb: fb)
    plugin_strip_folded = frozenset(k.upper() for k in plugin_strip)
    registered = _per_call_secret_env()
    lookups = _profile_alias_lookups()
    # Exact names only (no numbered siblings); unlike provider keys, env_passthrough may register them.
    plugin_secrets = plugin_secret_env()
    for key, value in items.items():
        if key.startswith(_HERMES_PROVIDER_ENV_FORCE_PREFIX):
            if not unwrap_force:
                continue
            key = key[len(_HERMES_PROVIDER_ENV_FORCE_PREFIX):]
            if not _is_hermes_internal_secret(key):
                out[key] = value
            continue
        if _is_hermes_internal_secret(key) or key.upper() in plugin_strip_folded:
            continue
        # The bound (and the launch) profile's ``<NAME>_<PROFILE>`` spelling is its <NAME> credential:
        # withheld with it, and no passthrough or carve-out names the suffixed spelling.
        if any((alias := of(key)) and (alias in plugin_strip_folded or _is_withheld_credential_name(alias, registered))
               for of in lookups):
            continue
        first_party = _is_terminal_first_party_env(key)
        # Tier 1 is stripped here as in hermes_subprocess_env; only the context-gated BUZZ_* carve-out
        # outranks it, never an env_passthrough registration.
        if _is_always_strip(key) and not first_party:
            continue
        passthrough = is_env_passthrough(key)
        if ((_is_provider_env_blocklisted(key, registered) or key.upper() in plugin_secrets)
                and not (passthrough or first_party)):
            continue
        if passthrough and not first_party:
            value = resolve_passthrough_value(key, value)
        if value is not None:
            out[key] = value


def _finalize_child_env(env: dict) -> dict:
    """Guards shared by every spawn surface: profile-home propagation, session-context
    bridging, Hermes-owned PYTHONPATH + venv-marker strip, MSYS defaults, delegate_task
    Kanban scrub. Returns the (possibly new) dict."""
    _apply_profile_home(env)
    _inject_session_context_env(env)
    _strip_hermes_owned_pythonpath_and_runtime_markers(env)
    strip_supervised_process_identity(env)
    _apply_windows_msys_bash_env_defaults(env)
    from agent.delegation_context import delegated_child_subprocess_env
    return delegated_child_subprocess_env(env)


def _scrubbed_env(parts, plugin_strip: frozenset, fix_path) -> dict:
    """Filter each ``(items, unwrap_force)`` in *parts* into one env, rewrite PATH via
    *fix_path* (always prepending the hermes install dir so bare ``hermes`` resolves
    for children of a systemd/cron-launched gateway), then apply the shared guards."""
    out: dict[str, str] = {}
    for items, unwrap_force in parts:
        _filter_secret_env(drop_bridge_markers(dict(items)), out, unwrap_force=unwrap_force,
                           plugin_strip=plugin_strip)
    # Declared names the bound profile scope holds but the process env never did (a routed
    # profile's own .env / sources) — the filter above can only see names already present.
    # Unguarded on purpose: a scope/config failure here must be loud, not silently drop the
    # declared secret again (#114209); _scrub_child_env calls it the same way.
    from terminal_backends.env_passthrough import scoped_passthrough_additions
    strip_folded = {k.upper() for k in plugin_strip}  # case-folded like _filter_secret_env
    lookups = _profile_alias_lookups()  # and the profile-suffixed spelling of a strip key, as there
    out.update((k, v) for k, v in scoped_passthrough_additions(out).items()
               if k.upper() not in strip_folded and not any(of(k) in strip_folded for of in lookups))
    path_key = _path_env_key(out)
    # Keep bare ``hermes`` invocations available to child jobs even when the gateway was launched by a
    # service manager or cron without the console script's directory on PATH. The terminal environment
    # already applies this invariant; Cron scripts use this sanitizer directly (#92998).
    if path_key is not None:
        out[path_key] = _prepend_hermes_bin_dir(fix_path(out.get(path_key, "")))
    return _finalize_child_env(out)


def _sanitize_subprocess_env(base_env: dict | None, extra_env: dict | None = None) -> dict:
    """Filter Hermes-managed secrets from a subprocess environment (background/PTY
    spawn path, search workers, computer-use driver, user-script runners)."""
    return _scrubbed_env([(strip_git_repo_location_env(dict(base_env or {})), False), (extra_env or {}, True)],
                         _plugin_terminal_env_strip_keys(), lambda p: p)


def _terminal_env(env: dict) -> dict:
    """*env* with the user's tools first on PATH (``_user_tools_first``), for background commands,
    stamped as a turn's child like a foreground command (:func:`_make_run_env`)."""
    path_key = _path_env_key(env)
    if path_key is not None:
        env[path_key] = _user_tools_first(env[path_key])
    return mark_turn_child_env(env)


def hermes_subprocess_env(
    *, inherit_credentials: bool = False, base_env: dict[str, str] | None = None
) -> dict[str, str]:
    """Sanitize a non-terminal child's environment (no skill passthrough).

    Bot, GitHub and remote-compute secrets never pass through; provider/tool
    credentials pass only with ``inherit_credentials=True`` for children that
    need them. Callers needing one other secret should add only that key back.
    ``base_env`` lets an already curated environment use the same policy.
    Terminal and execute_code spawns use the skill-aware sanitizer instead.
    """
    env = dict(base_env) if base_env is not None else os.environ.copy()
    env = _scrub_credentials(env, inherit_credentials=inherit_credentials)
    env.setdefault("PYTHONUTF8", "1")  # Windows UTF-8 safety for spawned processes
    return _finalize_child_env(env)


def _scrub_credentials(env: dict, *, inherit_credentials: bool, target_home: str | None = None) -> dict:
    """Tier 1 (always) and, unless ``inherit_credentials``, Tier 2 provider/tool credentials, in place.
    *target_home*: the served home the child is for, when it is not the bound one."""
    # Credential names fold to uppercase for membership: on Windows the env block
    # itself is case-insensitive, so a lowercase-stored ``gh_token`` IS GH_TOKEN.
    home_secrets = _home_adapter_secret_env()  # one manifest stamp per scrub
    # Secret-source bootstrap tokens are Tier 1 at call time: a plugin source registers after
    # the frozen sets snapped, so its token must strip even under inherit_credentials (#161034).
    strip_folded = (_ALWAYS_STRIP_FOLDED | _plugin_terminal_env_strip_folded()
                    | home_secrets | _bootstrap_token_env_now())
    registered = _registry_adapter_secret_env() | _home_declared_key_env()  # home_secrets already strip above
    lookups = _profile_alias_lookups(target_home)

    def withheld(key: str) -> bool:
        return (key.upper() in strip_folded or _is_op_vault_auth(key)
                or (not inherit_credentials and _is_provider_env_blocklisted(key, registered))
                or _is_hermes_internal_secret(key))

    drop_bridge_markers(env)
    for key in list(env):
        # A judged profile's ``<NAME>_<PROFILE>`` spelling is its <NAME> credential. A child Hermes runs
        # for itself keeps it: its own gateway or a ``key_cmd`` may be configured by that very name.
        if (withheld(key) or key.startswith(_HERMES_PROVIDER_ENV_FORCE_PREFIX)
                or (not inherit_credentials and any((alias := of(key)) is not None and withheld(alias) for of in lookups))):
            del env[key]
    return env


def build_subprocess_env(
    base: Mapping[str, str] | None = None, *, inherit_profile_home: bool = True,
    scrub_secrets: bool = True, extra: Mapping[str, str] | None = None,
    strip_launch_profile: bool = False) -> dict[str, str]:
    """Single factory for child-process envs. ``base=None`` snapshots ``os.environ``.
    ``scrub_secrets=True`` -> :func:`_sanitize_subprocess_env` (profile home inherent,
    ``inherit_profile_home`` ignored). ``scrub_secrets=False`` keeps the base's secrets
    (git credential flows, ``bws``/``op``); ``inherit_profile_home``
    bridges HERMES_HOME + HOME and ``extra`` is applied last so caller overrides win. Both modes
    drop the supervised process's own identity (:func:`strip_supervised_process_identity`).
    ``strip_launch_profile`` drops the LAUNCH profile's ``.env`` residue from the base first
    (:func:`strip_launch_profile_env`; a no-op unless a routed home is active) so a child that
    acts for a routed profile sees only that profile's declared names, never the launch profile's.
    Under multiplex semantics it then overlays the bound secret scope (the routed profile's own
    ``.env`` + source values, which never enter ``os.environ``) and re-applies the managed keys,
    all BEFORE the scrub, so those values pass the same scrub / passthrough rules as any other."""
    env: dict[str, str] = dict(base) if base is not None else os.environ.copy()
    if strip_launch_profile:
        strip_launch_profile_env(env)
        from agent.secret_scope import current_secret_scope, is_multiplex_active
        if is_multiplex_active():
            # Single-profile: the scope IS os.environ, so overlaying it would only re-sanitize
            # values the child already inherits byte-identical.
            env.update(current_secret_scope() or {})
            # Administrator-managed values keep their precedence over the routed profile's own .env,
            # exactly as they do in the launch process (``_apply_managed_env`` applies them last).
            restore_managed_env(env)
    if scrub_secrets:
        return _sanitize_subprocess_env(env, dict(extra) if extra else None)
    if inherit_profile_home:
        _apply_profile_home(env)
    if extra:
        env.update(extra)
    strip_supervised_process_identity(env)
    from agent.delegation_context import delegated_child_subprocess_env
    return delegated_child_subprocess_env(env)


def served_profile_child_env(
    base: Mapping[str, str] | None = None, *, target_home: str | Path | None = None,
    inherit_credentials: bool = False, own_profile: bool | None = None,
    template_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Child env for a process that acts FOR the active (possibly served) profile: ``hermes -p X``
    workers, ``key_cmd`` helpers, browser drivers. The process env is the LAUNCH profile's. When the
    target is a ROUTED home (not the launch profile's — under multiplex or a Desktop/dashboard backend
    serving ``?profile=`` with the flag off) the launch ``.env`` residue and bridged ``TERMINAL_*`` are
    dropped (``strip_launch_profile_env``) AND every provider/tool credential is scrubbed from the base
    regardless of provenance: a key systemd / Compose / the shell injected into the launch process was
    never recorded in ``.env`` or a source snapshot, so a name-based strip cannot see it and the target
    overlay cannot remove it. ``inherit_credentials=True`` is for children that legitimately run with
    the profile's credentials (they run the agent or mint its token): the target profile's own secrets
    (its ``.env`` + hydrated sources, what a standalone ``hermes -p X`` loads itself) are overlaid — never
    a sibling profile's. Under multiplex with neither a target nor a bound scope the call raises
    (``get_secret``'s fail-closed contract): minting with the launch environ would sign in as the wrong
    profile. ``False`` keeps the provider scrub; the caller re-adds the few keys the child needs via
    ``get_secret``. ``target_home`` defaults to the active override; ``base`` replaces the
    ``hermes_subprocess_env`` snapshot. The deployment's launch stamps (``DEPLOYMENT_STAMP_ENV``) are
    removed last, whatever *base* or the profile overlay carried. ``own_profile`` is whether the target is the
    launch profile, for a caller that decided it by another rule (the plugin host, by the key the process
    remembered for its own path); by default ``_is_routed_home`` answers by where the process's own path
    leads now. It decides the launch-residue strip, the credential scrub, the overlay's templates, the
    bootstrap tokens and the bridge markers. ``template_env`` is what the launch profile's ``.env`` templates
    resolve against in place of the live env (the plugin host passes the frozen env its launcher used)."""
    return drop_deployment_stamps(_profile_child_env(base, target_home, inherit_credentials, own_profile,
                                                     template_env))


def served_model_cli_env() -> dict[str, str]:
    """Env for a child that drives a model for the active profile: an ACP agent, ``codex app-server``.
    While a routed profile's turn runs (the home override, else the bound scope's stamped home, is
    not the launch home) it gets that profile's credentials (:func:`served_profile_child_env`), never
    the launch profile's, with the Tier-1 secrets the overlay carried (bot tokens, a vault bootstrap
    token) stripped again. The launch profile's own child is built as before."""
    override = get_hermes_home_override()
    target = override or current_secret_scope_home()
    if not (target and _is_routed_home(target)):
        return hermes_subprocess_env(inherit_credentials=True)
    # The scrub reads the active home's policy (a renamed vault token): a scope stamped for the
    # target with no override is scrubbed under the target's home, its bound secrets kept.
    with contextlib.nullcontext() if override else bind_state(
            scope_for_profile(target), secrets=current_secret_scope(), terminal=False):
        return hermes_subprocess_env(inherit_credentials=True,
                                     base_env=served_profile_child_env(target_home=target, inherit_credentials=True))


def drop_deployment_stamps(env: dict[str, str]) -> dict[str, str]:
    """Remove ``DEPLOYMENT_STAMP_ENV`` from *env* in place, any casing (a Windows env block is not
    case-sensitive), for a child built from an unscrubbed base that is not a gateway."""
    for name in [key for key in env if key.upper() in DEPLOYMENT_STAMP_ENV]:
        del env[name]
    return env


def _profile_child_env(
    base: Mapping[str, str] | None, target_home: str | Path | None, inherit_credentials: bool,
    own_profile: bool | None = None, template_env: dict[str, str] | None = None,
) -> dict[str, str]:
    from agent.secret_scope import (
        UnscopedSecretError, build_profile_secret_scope, current_secret_scope, is_multiplex_active)
    from hermes_constants import apply_scratch_tmp_env, get_hermes_home_override
    env = dict(base) if base is not None else hermes_subprocess_env(inherit_credentials=inherit_credentials)
    if base is not None:
        strip_supervised_process_identity(env)
    target = str(target_home or get_hermes_home_override() or "")
    routed = bool(target) and (_is_routed_home(target) if own_profile is None else not own_profile)
    if target:
        env["HERMES_HOME"] = target
        apply_scratch_tmp_env(env)  # TMPDIR follows the served home, like HOME does
        if routed:
            strip_launch_profile_env(env, target, routed=True)
            _scrub_credentials(env, inherit_credentials=False, target_home=target)
    if inherit_credentials:
        if target:
            secrets = build_profile_secret_scope(Path(target), process_home=own_profile, template_env=template_env)
        else:
            secrets = current_secret_scope()
            if secrets is None and is_multiplex_active():
                raise UnscopedSecretError(
                    "", "served_profile_child_env(inherit_credentials=True) called with no target home and "
                    "no profile secret scope bound while multiplexing is on; the child would inherit the "
                    "launch profile's credentials. Bind the profile scope (or pass target_home) at the spawn site.")
        env.update((k, v) for k, v in (secrets or {}).items() if v is not None)
        if not (routed if target else secrets is not None):
            _restore_bootstrap_tokens(env, os.environ if base is None else base)
    _carry_bridge_markers(env, base if base is not None else os.environ, own_profile=not routed)
    return env


def keep_deployment_stamps(env: dict, source: Mapping[str, str] | None = None) -> dict:
    """Put the deployment's launch stamps (``DEPLOYMENT_STAMP_ENV``) from *source* (the process env)
    into the env of a gateway this process starts, where the scrub removed them. A value already in
    *env* (the target profile's own ``GATEWAY_RELAY_SLEEP_URL``) is kept."""
    source = os.environ if source is None else source
    for name in DEPLOYMENT_STAMP_ENV:
        if source.get(name) and not env.get(name):
            env[name] = source[name]
    return env


def _carry_bridge_markers(env: dict, source: Mapping[str, str], *, own_profile: bool) -> None:
    """Keep a YAML-bridge ownership marker only on a child that serves the launch profile itself and
    still holds the exact value the marker's digest names: that child (a daemon restart) re-bridges
    the same ``config.yaml`` and must know which inherited values are the bridge's to refresh. A child
    for any other profile, or one whose scrub dropped or replaced the value, never sees a marker."""
    for key in [k for k in env if k.upper().startswith(BRIDGED_ENV_MARKER_PREFIX)]:
        del env[key]
    if not own_profile:
        return
    for key, digest in source.items():
        name = key[len(BRIDGED_ENV_MARKER_PREFIX):]
        if key.startswith(BRIDGED_ENV_MARKER_PREFIX) and name and bridged_env_digest(env.get(name)) == digest:
            env[key] = digest


def _restore_bootstrap_tokens(env: dict[str, str], source: Mapping[str, str]) -> None:
    """A credentialed child of the launch home (a gateway it starts, a ``key_cmd`` helper such as
    ``op read``) authenticates to the home's vault itself, so it keeps the bootstrap token and the
    1Password session/Connect credentials the Tier-1 scrub removed, from the process env (systemd,
    Docker ``-e``) or ``.env`` (an overlay wins). The token names are the ones the scrub removed
    (:func:`_bootstrap_token_env_now`), renamed tokens included."""
    names = _bootstrap_token_env_now()
    for key, value in source.items():
        if (key.upper() in names or _is_op_vault_auth(key)) and key not in env and value:
            env[key] = value


def gateway_child_env(target_home: str | Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Child env for a gateway this process starts on *target_home*: that profile's environment,
    with each launch stamp it lacks filled from *base* (``keep_deployment_stamps``). A gateway for
    the launch profile itself (a restart) also keeps the launch dashboard login's username and
    password verifier, which the Tier-1 scrub removes from every other child: either may come only
    from the process env (systemd ``Environment=``) while the rest sits in config.yaml."""
    source = os.environ if base is None else base
    env = keep_deployment_stamps(_profile_child_env(base, target_home, True), source)
    return keep_launch_login_name(env, target_home, source)


def keep_launch_login_name(env: dict, target_home: str | Path, source: Mapping[str, str] | None = None) -> dict:
    """Put the launch dashboard login's username and password verifier from *source* (the process
    env) into the env of a child that starts *target_home*'s gateway, when that home is the launch
    profile's own, with the vault credentials that gateway authenticates with
    (:func:`_restore_bootstrap_tokens`); a routed profile's gateway never gets them."""
    source = os.environ if source is None else source
    if _is_routed_home(target_home):
        return env
    for name in DASHBOARD_LAUNCH_LOGIN_ENV:
        if source.get(name) and not env.get(name):
            env[name] = source[name]
    _restore_bootstrap_tokens(env, source)
    return env


def host_gateway_child_env(
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Child env for the host gateway: the default profile's secrets, never the launcher's.

    ``served_profile_child_env`` — not ``os.environ.copy()``. A profile-scoped parent
    (desktop, fleet restart, detached watcher) must not donate its dotenv to the
    multiplexer that owns the primary adapter map.
    """
    from hermes_constants import get_default_hermes_root
    return gateway_child_env(get_default_hermes_root(), base)


def _is_routed_home(target_home: str | Path) -> bool:
    """True when ``target_home`` is not the process's own (launch) home.

    Same launch-home identity as ``agent.secret_scope.serves_routed_profile()``: under a host that
    mirrors the served profile into ``HERMES_HOME``, the live env var names the served home and the
    launch residue would never be stripped from that profile's child env."""
    return not is_process_home(Path(target_home))


def strip_launch_profile_env(env: dict, target_home: str | Path | None = None, *, routed: bool | None = None,
                             bridged_terminal: bool = True) -> dict:
    """Drop the LAUNCH profile's residue from a child env built for another served profile.
    ``os.environ`` holds the default profile's ``.env`` and its bridged ``TERMINAL_*`` settings;
    the secret scrub removes credentials but not settings (``HERMES_MODEL``, ``TERMINAL_ENV``,
    ``HERMES_LANGUAGE``...), so a standalone ``hermes -p X`` worker and a served one saw different
    envs. The child re-loads X's own ``.env`` and bridges X's config itself. ``target_home``
    defaults to the active home override; no-op when there is no target or the target IS the
    launch profile. The authority test is "does this task serve a routed home", not "is the
    gateway-wide multiplex flag on": the Desktop/dashboard backend serves ``?profile=B`` by
    installing a HERMES_HOME override without that flag. *routed* is that answer from a caller that
    decided it by another rule (``served_profile_child_env``'s *own_profile*). ``bridged_terminal=False``
    keeps a ``TERMINAL_*`` setting the launch ``.env`` and sources did not supply, for a caller that
    drops the launch config's own bridged settings itself (the dashboard chat)."""
    from hermes_constants import get_hermes_home_override, get_routing_process_hermes_home
    target = target_home or get_hermes_home_override()
    if not target or not (_is_routed_home(target) if routed is None else routed):
        return env
    launch_home = get_routing_process_hermes_home()
    from hermes_cli.config import TERMINAL_CONFIG_ENV_MAP
    # Folded strip: on Windows the env block is case-insensitive, so residue
    # stored under a variant casing is the same variable and must go too. The
    # selection folds the same way so a lowercase ``path`` in .env is still
    # recognized as a global name and left alone.
    # Current file AND every key any dotenv load put into os.environ this process lifetime: a key
    # removed or renamed in the launch .env after boot is still in os.environ with the old value, and
    # a re-parse of the file alone no longer names it (#107695 review). External secret sources
    # (vault, 1Password, ...) write their names into the same shared os.environ, and a name the
    # LAUNCH profile's source supplied is not the target profile's to see; the caller's scope
    # overlay puts back exactly the ones the target's own sources supply. The administrator-managed
    # .env is NOT residue: its values are policy for every profile (``_apply_managed_env`` applies
    # it last, with override, so it beats the user's own .env) — leave them in place. Neither is
    # the config backend's deployment (which backend, which plane, which instance): it is the
    # instance's, and a child without it reads the target profile's config from another backend.
    from hermes_cli.config_backend import deployment_env_names
    from hermes_cli.env_loader import launch_dotenv_keys, managed_dotenv_keys, source_supplied_names
    managed_names = {key.upper() for key in managed_dotenv_keys()} | set(deployment_env_names())
    residue_names = {
        key.upper() for key in
        set(load_env_file(launch_home / ".env")) | set(launch_dotenv_keys())
        | (set(TERMINAL_CONFIG_ENV_MAP.values()) if bridged_terminal else set()) | set(source_supplied_names())
        if not is_global_env(key.upper()) or key.upper().startswith("TERMINAL_")} - managed_names
    drop_bridge_markers(env)  # the LAUNCH profile's YAML values and their markers, never the target's
    for key in [k for k in env if k.upper() in residue_names]:
        del env[key]
    # Authorization gates are the one residue a name list cannot see: a unit-file ``Environment=``
    # or an operator export never appears in the launch ``.env``, the secret scrub ignores
    # non-credentials, and the target's own ``.env`` rarely defines the key to overwrite it (#113270).
    return strip_profile_gate_env(env)


def restore_managed_env(env: dict) -> dict:
    """Re-apply the administrator-managed ``.env`` values over *env* — call AFTER a routed profile's scope
    has been overlaid. ``_apply_managed_env`` gives those keys precedence over the user's own ``.env`` in
    the launch process; a routed child must see the same precedence, or the routed user's value for a
    managed key (``ORG_POLICY_FLAG=user-value``) silently wins over policy."""
    from hermes_cli.env_loader import managed_dotenv_keys
    for key in managed_dotenv_keys():
        if key in os.environ:
            env[key] = os.environ[key]
    return env


# --- Shell discovery ---
def _find_bash() -> str:
    """Resolve the shell Hermes runs commands with. Owned by pm (the store
    is the authority on bundled bash); this is a thin wrapper over
    pm.shell() for callers that need a bash binary."""
    import pm.shell

    bash = pm.shell.bash()
    if bash:
        return bash
    raise RuntimeError(
        "No shell found. Hermes needs bash (Git for Windows on Windows). "
        "Run `hermes pm install` or reinstall the bundle."
    )


_git_bash_bin_dirs_cache: list[str] | None = None


def _git_bash_bin_dirs() -> list[str]:
    """Git Bash's coreutils dirs in ``/etc/profile`` order (mingw first so coreutils
    beat System32 lookalikes); ``[]`` off Windows. A non-login ``bash -c`` (fallback
    when ``bash -l`` is broken) never sources ``/etc/profile``, so without these
    ``cat``/``mktemp``/``mv`` are missing and commands exit 127."""
    global _git_bash_bin_dirs_cache
    if _git_bash_bin_dirs_cache is None:
        _git_bash_bin_dirs_cache = _compute_git_bash_bin_dirs() if _IS_WINDOWS else []
    return _git_bash_bin_dirs_cache


def _compute_git_bash_bin_dirs() -> list[str]:
    try:
        bash = _find_bash()
    except Exception:
        return []
    parent = os.path.dirname(os.path.dirname(bash))  # bash in <root>\bin or <root>\usr\bin (MinGit)
    root = os.path.dirname(parent) if os.path.basename(parent).lower() == "usr" else parent
    subs = ("ucrt64/bin", "clangarm64/bin", "mingw64/bin", "mingw32/bin", "usr/local/bin", "usr/bin", "bin")
    dirs = (os.path.join(root, *sub.split("/")) for sub in subs)
    return list(dict.fromkeys(d for d in dirs if os.path.isdir(d)))


def _prepend_missing_path_entries(existing_path: str, dirs: list[str]) -> str:
    """Prepend *dirs* missing from *existing_path* (``os.pathsep``); an already-listed
    dir keeps its position; unchanged input when nothing is missing."""
    entries = [e for e in existing_path.split(os.pathsep) if e]
    missing = [d for d in dirs if d not in entries]
    return os.pathsep.join([*missing, *entries]) if missing else existing_path


def _user_tools_first(existing_path: str) -> str:
    """*existing_path* with the user's tools before Hermes's (``pm.user_facing``) and, on
    Windows, Git Bash's dirs first. They go first even when already listed: they are store
    dirs that now sit behind the user's entries, and a non-login ``bash -c`` needs its
    coreutils ahead of System32's lookalikes."""
    from pm.user_facing import user_facing_path

    path = user_facing_path(existing_path)
    bash_dirs = _git_bash_bin_dirs()
    keys = {os.path.normcase(d) for d in bash_dirs}
    rest = [p for p in path.split(os.pathsep) if p and os.path.normcase(p) not in keys]
    return os.pathsep.join([*bash_dirs, *rest]) if bash_dirs else path


def _terminal_path(existing_path: str) -> str:
    """The PATH of one terminal command, completed and with the user's tools first, from one look at the tool store."""
    with one_store_lookup():
        return _user_tools_first(_append_missing_sane_path_entries(existing_path))


# POSIX-sh-family shells that understand spawn_local's ``[shell, "-lic", "set +m; …"]``
# invocation; fish, csh/tcsh, nushell, elvish, xonsh would error, so _find_shell
# falls back to bash for them.
# (#42203)
_SPAWN_COMPATIBLE_SHELLS = frozenset({"bash", "zsh", "sh", "dash", "ksh", "mksh"})


def _find_shell() -> str:
    """User's login shell for background spawning: ``$SHELL`` on POSIX when it is an
    executable sh-family shell, else ``_find_bash``. macOS's system bash 3.2 under
    ``-l`` with stdin ``/dev/null`` sources ``~/.bash_profile``, which often
    ``exec /bin/zsh -l`` and drops ``-c`` — the command silently never runs."""
    user_shell = "" if _IS_WINDOWS else os.environ.get("SHELL")
    if (user_shell and os.path.isfile(user_shell) and os.access(user_shell, os.X_OK)
            and Path(user_shell).name in _SPAWN_COMPATIBLE_SHELLS):
        return user_shell
    return _find_bash()


# --- PATH completion for the terminal subshell ---

# Standard PATH entries for environments with minimal PATH.
_SANE_PATH = ("/opt/homebrew/bin:/opt/homebrew/sbin:"
              "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")

# Cached directory containing the ``hermes`` console-script.
# ``_SENTINEL`` distinguishes "not resolved yet" from a resolved ``None``.
_SENTINEL = object()
_HERMES_BIN_DIR: str | None | object = _SENTINEL
# True when the cached dir is a sealed payload's own launcher dir (see below).
_HERMES_BIN_DIR_IS_PAYLOAD = False


def _resolve_hermes_bin_dir() -> str | None:
    """Directory holding the ``hermes`` console-script, or None (cached). A gateway
    launched by systemd/cron/a desktop launcher lacks the install dir on PATH and bare
    ``hermes`` exits 127. Order: a sealed payload's own launcher dir; ``which``; absolute
    ``sys.argv[0]`` naming a real hermes executable; ``sys.executable``'s dir if it holds
    the shim."""
    global _HERMES_BIN_DIR, _HERMES_BIN_DIR_IS_PAYLOAD
    if _HERMES_BIN_DIR is not _SENTINEL:
        return _HERMES_BIN_DIR if isinstance(_HERMES_BIN_DIR, str) else None
    from pm.environments import payload_command_dir

    # A payload's venv also holds a `hermes`, but on Windows its redirector names the
    # build machine's interpreter, so PATH order must not decide which copy children get.
    payload_dir = payload_command_dir(Path(project_root_str()))
    if payload_dir is not None and payload_dir.is_dir():
        _HERMES_BIN_DIR, _HERMES_BIN_DIR_IS_PAYLOAD = str(payload_dir), True
        return _HERMES_BIN_DIR
    which = shutil.which("hermes")
    argv0 = sys.argv[0] if sys.argv else ""
    base = os.path.basename(argv0).lower()
    exe_dir = os.path.dirname(sys.executable) if sys.executable else ""
    shim = "hermes.exe" if _IS_WINDOWS else "hermes"
    if which:
        candidate = os.path.dirname(which)
    elif (os.path.isabs(argv0) and (base == "hermes" or base.startswith("hermes."))
            and os.path.isfile(argv0)):
        candidate = os.path.dirname(argv0)
    else:
        candidate = exe_dir if exe_dir and os.path.isfile(os.path.join(exe_dir, shim)) else None
    _HERMES_BIN_DIR = candidate if candidate and os.path.isdir(candidate) else None
    _HERMES_BIN_DIR_IS_PAYLOAD = False
    return _HERMES_BIN_DIR


def _prepend_hermes_bin_dir(existing_path: str) -> str:
    """Prepend the hermes install dir to ``existing_path`` if missing. A sealed payload's
    launcher dir moves to the front even when already listed: a login PATH can list
    another install's ``hermes`` ahead of it."""
    bin_dir = _resolve_hermes_bin_dir()
    if bin_dir and _HERMES_BIN_DIR_IS_PAYLOAD:
        rest = [entry for entry in existing_path.split(os.pathsep) if entry and entry != bin_dir]
        return os.pathsep.join([bin_dir, *rest])
    return _prepend_missing_path_entries(existing_path, [bin_dir] if bin_dir else [])


def _managed_runtime_path_entries() -> list[str]:
    """Return existing Hermes-managed runtime dirs for the terminal subshell PATH.

    The terminal tool spawns a subshell whose PATH is the agent process's PATH
    plus ``_SANE_PATH``. Neither carries the runtimes Hermes installs for
    itself, so on a machine where Hermes provisioned its own toolchain a
    command the agent runs resolves a system copy instead — or nothing at all:

    - the pm store's node/npm entries — installed to satisfy the desktop
      toolchain; the agent's shell deserves the same.
    - ``$HERMES_HOME/bin`` — the managed ``uv``. ``install.sh`` writes it there
      and nothing has ever put that directory on PATH, so an install whose only
      uv is the managed one looks uv-less to both the agent and the model.

    Resolved per call rather than cached in a module constant because
    ``get_hermes_home()`` is profile-scoped and a managed runtime can appear
    mid-process (a lazy pm install, a first browser install).
    """
    try:
        import pm
        from hermes_constants import get_hermes_home

        env = pm.env_for("npm", base_env={"PATH": ""})
        managed = [Path(d) for d in env.get("PATH", "").split(os.pathsep) if d]
        candidates = [*managed, get_hermes_home() / "bin"]
        return [str(d) for d in candidates if d.is_dir()]
    except Exception:
        return []


def _user_local_bin_entries() -> list[str]:
    """``~/.local/bin`` when it exists — the pip --user / pipx / uv-tool install
    target. A backend launched by a non-interactive SSH session, systemd or a GUI
    launcher inherits a PATH without it (only the login shell adds it), so CLIs
    installed there were ``command not found`` from the terminal tool (#111778)."""
    local_bin = Path.home() / ".local" / "bin"
    try:
        return [str(local_bin)] if local_bin.is_dir() else []
    except OSError:
        # HOME can point at a directory this process may not traverse (CI runs
        # with HOME=/root as an unprivileged user); such a home has no usable
        # ~/.local/bin either.
        return []


def _append_missing_sane_path_entries(existing_path: str) -> str:
    """Normalised POSIX PATH with missing sane entries appended: empty entries
    dropped (shells read them as cwd), duplicates collapsed (first wins), then
    missing ``_SANE_PATH`` / managed-runtime / ``~/.local/bin`` dirs appended so
    user entries keep precedence. Windows is a no-op passthrough (native ``;``
    PATH untouched)."""
    if _IS_WINDOWS:
        return existing_path
    # dict preserves first-occurrence order; empty entries dropped.
    ordered = dict.fromkeys(entry for entry in existing_path.split(":") if entry)
    ordered.update(dict.fromkeys([*_SANE_PATH.split(":"), *_managed_runtime_path_entries(),
                                  *_user_local_bin_entries()]))
    return ":".join(ordered)


def _apply_windows_msys_bash_env_defaults(env: dict) -> None:
    """Disable MSYS argument path conversion (``/FO`` -> ``C:/.../git/FO`` breaks
    tasklist/schtasks/wmic/``cmd /c``). Git for Windows honors ``MSYS_NO_PATHCONV``;
    MSYS2/Cygwin bash honor ``MSYS2_ARG_CONV_EXCL`` — set both; users can override.

    Git Bash rewrites arguments that look like Unix paths (``/FO``, ``/TN``, ``/Create``) into
    ``C:/.../git/FO``-style paths, which breaks native Windows commands such as ``tasklist``, ``schtasks``,
    and ``wmic``. Hermes runs terminal commands through bash on Windows, so set the standard MSYS opt-out by
    default. Refs #56700.
    MSYS2-proper and Cygwin bash (which ``_find_bash`` can still return via the final ``shutil.which``
    fallback) ignore it and honor ``MSYS2_ARG_CONV_EXCL`` instead, so set both. ``*`` disables all argv
    conversion — the semantic equivalent of ``MSYS_NO_PATHCONV=1``. Also fixes ``cmd /c`` mangling (#56147).
    """
    if _IS_WINDOWS:
        env.setdefault("MSYS_NO_PATHCONV", "1")
        env.setdefault("MSYS2_ARG_CONV_EXCL", "*")


def _path_env_key(run_env: dict) -> str | None:
    """PATH env key to update without altering Windows casing (``Path`` vs ``PATH``);
    None when a Windows env has no PATH key at all."""
    return next((k for k in run_env if k.upper() == "PATH"), None) if _IS_WINDOWS else "PATH"


def routed_terminal_base() -> dict:
    """The process env a served profile's terminal children start from. The process env is the
    LAUNCH profile's; under a routed home override its ``.env`` residue is dropped first
    (``strip_launch_profile_env``, a no-op for the launch profile). Under multiplex the bound scope
    overlays it next — the same semantics as ``build_subprocess_env(strip_launch_profile=True)`` —
    so a served profile's commands run with its own ``.env``/source names (launch-residue values
    lose, managed policy keys keep precedence) instead of only the names the launch process also
    happened to define (#142798). The caller's scrub still filters every value."""
    base = strip_launch_profile_env(os.environ.copy())
    from agent.secret_scope import current_secret_scope, is_multiplex_active
    if is_multiplex_active():
        # First-party context credentials (``BUZZ_*``) keep the process value when the
        # context entitles them — the scope is the routed profile's ``.env``, never the
        # platform context ("never scope-resolved", as in ``_filter_secret_env``).
        base.update(
            {k: v for k, v in (current_secret_scope() or {}).items()
             if not _is_terminal_first_party_env(k)})
        restore_managed_env(base)
    return base


def _make_run_env(env: dict) -> dict:
    """Build a run environment with a sane PATH and provider-var stripping, from
    :func:`routed_terminal_base` so the backend's own ``env`` and the served profile's own names
    are what the child sees. A local session's client toolchain (PATH, venv, nvm/pyenv/conda:
    ``agent.session_client_env``) replaces the daemon's beneath the backend's own ``env``."""
    from agent.session_client_env import toolchain_environ
    base = routed_terminal_base()
    run_env = _scrubbed_env(
        [(strip_git_repo_location_env(dict(toolchain_environ(base))) | env, True)],
        _plugin_terminal_env_strip_keys(),
        _terminal_path,
    )
    # While this profile's Bot Desktop is running, its DISPLAY/XAUTHORITY/DBUS ride along so GUI
    # apps the agent launches from the terminal open on the Bot Screen the user is watching, not
    # on the user's own seat (#125830). host_published_env() is the pure read (no activity stamp — a
    # plain ``ls`` must not keep the screen alive past idle_stop_minutes; empty for a screen inside the
    # terminal backend), and it wins over the login snapshot's seat DISPLAY; a user who wants their own
    # seat uses an inline ``DISPLAY=:0 cmd`` prefix, which bash applies after this env. Empty (or module
    # missing) → the seat env passes through untouched.
    try:
        from bots.desktop.runtime import host_published_env
        published = host_published_env()
    except Exception:
        published = {}
    if published:
        run_env.update(published)
        run_env.pop("WAYLAND_DISPLAY", None)  # X11 desktop; a leaked Wayland socket flips GTK/Chromium backends
    # A `hermes chat -q` this command runs is this turn's request, not a person's (agent.turn_lineage).
    mark_turn_child_env(run_env)
    return run_env


# --- Hermes venv / repo-root detection (module-level, computed once) ---
# Owned here; read lazily by terminal_backends.local_pythonpath (tests patch here).
# The Electron app prepends the repo root to PYTHONPATH so the backend can ``import
# tools``; other subprocesses must not inherit it. Aliases: launchers may emit other
# spellings — the Windows gateway launcher renders Hermes-owned paths under the
# configured HERMES_HOME spelling (possibly a junction to another drive).
_hermes_repo_root: Path = Path(project_root_str())
_hermes_repo_root_aliases: tuple[Path, ...] = _build_hermes_repo_root_aliases(
    # The repo root as this file's own path spells it: one parent per dot in the module name.
    _hermes_repo_root, Path(__file__).absolute().parents[__name__.count(".")], get_process_hermes_home())
_in_venv: bool = (getattr(sys, "base_prefix", sys.prefix) != sys.prefix
                  or hasattr(sys, "real_prefix"))  # real_prefix: virtualenv<20
_hermes_site_packages: list[Path] | None = None  # lazily cached by local_pythonpath


# --- Login-shell init files ---
def _read_terminal_shell_init_config() -> tuple[list[str], bool]:
    """(shell_init_files, auto_source_bashrc) from config.yaml; defaults on any
    failure so terminal execution never breaks."""
    try:
        from hermes_cli.config import load_config
        terminal_cfg = (load_config() or {}).get("terminal") or {}
        files = terminal_cfg.get("shell_init_files") or []
        if not isinstance(files, list):
            files = []
        return [str(f) for f in files if f], bool(terminal_cfg.get("auto_source_bashrc", True))
    except Exception:
        return [], True


def _resolve_shell_init_files() -> list[str]:
    """Files to source before the login-shell snapshot (``~``/``${VAR}`` expanded,
    missing dropped). ``auto_source_bashrc`` applies only without an explicit list:
    ~/.profile and ~/.bash_profile first (no interactivity guard; where
    n/nvm/asdf/pyenv add PATH), ~/.bashrc last (Debian's returns early when
    non-interactive, but guard-less bashrcs keep working)."""
    explicit, auto_bashrc = _read_terminal_shell_init_config()
    candidates = explicit or (["~/.profile", "~/.bash_profile", "~/.bashrc"]
                              if auto_bashrc and not _IS_WINDOWS else [])
    resolved: list[str] = []
    for raw in candidates:
        try:
            path = os.path.expandvars(os.path.expanduser(raw))
            if path and os.path.isfile(path):
                resolved.append(path)
        except Exception:
            continue
    return resolved


def _prepend_shell_init(cmd_string: str, files: list[str]) -> str:
    """Prepend guarded, silent ``source <file>`` lines: ``set +e`` keeps going on
    errors, ``2>/dev/null`` hides noisy prompts, ``|| true`` neutralises the status."""
    if not files:
        return cmd_string
    safe = [p.replace("'", "'\\''") for p in files]
    prelude = ["set +e", *(f"[ -r '{p}' ] && . '{p}' 2>/dev/null || true" for p in safe)]
    return "\n".join(prelude) + "\n" + cmd_string


def _append_dropped_path_entries(cmd_string: str, parent_path: str) -> str:
    """Prepend a line that re-appends *parent_path* dirs the login profile dropped.

    A login profile can reset PATH outright (Debian's ``/etc/profile``, so every
    Debian/Ubuntu image and host), and the snapshot's ``export -p`` then pins the reset
    PATH over the spawn env for every later command: in the Docker image that loses
    ``/opt/hermes/bin`` and bare ``hermes`` exits 127 (#56634). Dropped dirs go AFTER
    the login PATH in parent order, so a command that resolved before still resolves
    to the same binary (the user's nvm/pyenv keep precedence); only commands that had
    no match gain one. Present entries are never duplicated; missing absolute dirs are skipped.
    Background commands (``ProcessRegistry.spawn_local``, ``bash -lic``, no snapshot) use
    this same prelude so the two paths cannot diverge."""
    if _IS_WINDOWS:
        return cmd_string  # native PATH stays ``;``-joined; bash sees a converted copy
    # Relative entries resolve against the shell's cwd, not ours, so only absolute ones are checked.
    entries = [d for d in dict.fromkeys(parent_path.split(":"))
               if d and (not os.path.isabs(d) or os.path.isdir(d))]
    if not entries:
        return cmd_string
    restore = (f"for __hermes_p in {' '.join(shlex.quote(d) for d in entries)}; do "
               'case ":$PATH:" in *":$__hermes_p:"*) ;; *) PATH="${PATH:+$PATH:}$__hermes_p" ;; esac; '
               "done; unset __hermes_p; export PATH")
    return restore + "\n" + cmd_string


def _prepare_background_command(cmd_string: str, parent_path: str, shell: str) -> str:
    """The foreground's PATH and alias repairs for a background login *shell*, which has no snapshot.
    bash parses line by line and execs the last command in place (the job keeps its own pid and name);
    zsh parses the whole string first, so only ``eval`` makes it see the repaired aliases. ``eval`` keeps
    a zsh parent that ignores SIGTERM, so a command naming none of the four keeps running in place."""
    if os.path.basename(shell) not in ("bash", "bash.exe") and re.search(r"\b(rm|cp|mv|ln)\b", cmd_string):
        cmd_string = f"eval {shlex.quote(cmd_string)}"
    return f"{_DROP_CONFIRMATION_ALIASES}; " + (_append_dropped_path_entries("", parent_path) or "\n") + cmd_string


# --- Process-group teardown (POSIX) ---
def _group_is_alive(proc, pgid: int) -> bool:
    """Reap the wrapper and probe whether any member of ``pgid`` is still alive."""
    with contextlib.suppress(Exception):
        proc.poll()
    try:
        os.killpg(pgid, 0)  # windows-footgun: ok — POSIX process-group alive probe
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, even if we cannot signal it
    return True


def _wait_for_group_exit(proc, pgid: int, timeout: float) -> bool:
    """Wait until the process group is gone, reaping the wrapper as we go (a dead
    but unreaped group leader still makes ``killpg(pgid, 0)`` succeed).
    POSIX-only; callers are behind the _IS_WINDOWS gate."""
    deadline = time.monotonic() + timeout
    while True:
        if not _group_is_alive(proc, pgid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _stop_foreground_scope_unit(proc) -> None:
    unit = getattr(proc, "_hermes_scope_unit", None)
    if unit and not systemd_scope._stop_systemd_unit(unit):
        logger.debug(
            "foreground scope %s could not be reaped; the unit may "
            "outlive the command (its cgroup still holds survivors)", unit)


@dataclass
class _PendingPosixGroupKill:
    proc: object
    pgid: int
    expected_start: object
    descendants: list
    term_sent_at: float

    @classmethod
    def finish_batch(cls, items: "list[_PendingPosixGroupKill]") -> None:
        _finish_posix_group_kills(items, stop_scopes=True)


def _snapshot_descendants(pid: int) -> list:
    """Best-effort recursive psutil child snapshot; empty on any failure so a broken
    psutil snapshot can never abort the process-group kill path."""
    try:
        import psutil  # health: allow PLC0415 -- optional dependency, lazy to avoid startup cost
    except ImportError:
        return []
    try:
        return psutil.Process(pid).children(recursive=True)
    except Exception:
        logger.debug("psutil descendant snapshot failed for pid %s", pid, exc_info=True)
        return []


def _signal_group_frozen(pgid, sig) -> None:
    """``killpg(pgid, sig)``, with the group stopped around it on macOS. macOS signals a
    group's members one by one, so a killed foreground child can wake its waiting shell
    before the shell is signalled, and the shell runs the next command of ``a; b`` during
    cancellation. Stopped, every member holds ``sig`` pending and takes it on SIGCONT before
    running another instruction. Linux signals the group under one lock and skips this.
    The stop is best-effort: a failure there must never block the signal itself."""
    darwin = sys.platform == "darwin"
    if darwin:
        with contextlib.suppress(OSError):
            os.killpg(pgid, signal.SIGSTOP)  # windows-footgun: ok — darwin only
    try:
        os.killpg(pgid, sig)  # windows-footgun: ok — POSIX only (see _IS_WINDOWS gate in caller)
    finally:
        if darwin:
            with contextlib.suppress(OSError):
                os.killpg(pgid, signal.SIGCONT)  # windows-footgun: ok — darwin only


def _start_posix_group_term(proc) -> _PendingPosixGroupKill | None:
    """Phase 1 of POSIX group teardown: snapshot descendants and send SIGTERM without waiting.
    Returns a pending token when the group needs a TERM grace wait + SIGKILL escalation, or
    None when teardown already completed."""
    expected_start = getattr(proc, "_hermes_pgid_start", None)
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        if (pgid := getattr(proc, "_hermes_pgid", None)) is None:
            raise
    descendants = _snapshot_descendants(proc.pid)
    if not _leader_is_ours(pgid, expected_start):
        _sweep_escaped_descendants(descendants, pgid)
        return None
    if pgid == os.getpgrp():
        _kill_known_pids(proc, descendants)
        _sweep_escaped_descendants(descendants, pgid)
        return None
    try:
        _signal_group_frozen(pgid, signal.SIGTERM)
    except ProcessLookupError:
        _sweep_escaped_descendants(descendants, pgid)
        return None
    except PermissionError:
        # macOS answers killpg with EPERM (not ESRCH) once the group's only members are unreaped
        # zombies (#116855). Signal snapshotted PIDs directly instead of letting EPERM escape.
        _kill_known_pids(proc, descendants)
        _sweep_escaped_descendants(descendants, pgid)
        return None
    return _PendingPosixGroupKill(proc, pgid, expected_start, descendants, time.monotonic())


def _complete_posix_group_item(item: _PendingPosixGroupKill, *, sweep: bool, stop_scopes: bool) -> None:
    if sweep:
        _sweep_escaped_descendants(item.descendants, item.pgid)
    if stop_scopes:
        _stop_foreground_scope_unit(item.proc)


def _sleep_until_earliest(earliest_due: float | None, pause: float = 0.05) -> None:
    if earliest_due is None:
        return
    sleep_s = min(pause, max(0.0, earliest_due - time.monotonic()))
    if sleep_s > 0:
        time.sleep(sleep_s)


def _escalate_posix_group(item: _PendingPosixGroupKill, *, stop_scopes: bool) -> tuple[_PendingPosixGroupKill, float] | None:
    if not _leader_is_ours(item.pgid, item.expected_start):
        # Leader exited during the grace window; do not SIGKILL a recycled PGID.
        _complete_posix_group_item(item, sweep=False, stop_scopes=stop_scopes)
        return None
    try:
        os.killpg(item.pgid, signal.SIGKILL)  # windows-footgun: ok — POSIX only (caller gated)
    except ProcessLookupError:
        _complete_posix_group_item(item, sweep=True, stop_scopes=stop_scopes)
        return None
    except PermissionError:
        _kill_known_pids(item.proc, item.descendants)
        _complete_posix_group_item(item, sweep=True, stop_scopes=stop_scopes)
        return None
    return (item, time.monotonic())


def _finish_posix_group_kills(
    items: list[_PendingPosixGroupKill],
    *,
    term_grace_s: float = 1.0,
    kill_wait_s: float = 2.0,
    stop_scopes: bool = False,
    fast_poll: bool = False,
) -> None:
    """Phase 2+3 of POSIX group teardown: share one TERM grace wait across all ``items``, fan out
    SIGKILL to survivors, share one exit wait, then sweep escaped descendants and stop scopes."""
    # Only capped ripgrep searches opt in. Keep terminal cleanup timing unchanged.
    pause = 0.001 if fast_poll else 0.05
    waiting = list(items)
    escalated: list[tuple[_PendingPosixGroupKill, float]] = []

    while waiting:
        now = time.monotonic()
        still_waiting: list[_PendingPosixGroupKill] = []
        earliest_due: float | None = None
        for item in waiting:
            if not _group_is_alive(item.proc, item.pgid):
                _complete_posix_group_item(item, sweep=True, stop_scopes=stop_scopes)
                continue
            due = item.term_sent_at + term_grace_s
            if now >= due:
                if (esc := _escalate_posix_group(item, stop_scopes=stop_scopes)) is not None:
                    escalated.append(esc)
            else:
                still_waiting.append(item)
                earliest_due = due if earliest_due is None else min(earliest_due, due)
        waiting = still_waiting
        if waiting:
            _sleep_until_earliest(earliest_due, pause)
            pause = min(0.05, pause * 2)

    while escalated:
        now = time.monotonic()
        still_escalated: list[tuple[_PendingPosixGroupKill, float]] = []
        earliest_due = None
        for item, kill_sent_at in escalated:
            due = kill_sent_at + kill_wait_s
            if not _group_is_alive(item.proc, item.pgid) or now >= due:
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    item.proc.wait(timeout=0.2)
                _complete_posix_group_item(item, sweep=True, stop_scopes=stop_scopes)
            else:
                still_escalated.append((item, kill_sent_at))
                earliest_due = due if earliest_due is None else min(earliest_due, due)
        escalated = still_escalated
        if escalated:
            _sleep_until_earliest(earliest_due)


def _sweep_escaped_descendants(descendants: list, pgid: int) -> None:
    """SIGKILL snapshotted survivors that escaped the process group via ``setsid``
    — after TERM→KILL so in-group members keep their grace; psutil's identity-aware
    Process skips recycled PIDs. POSIX-only (see _IS_WINDOWS gate in caller)."""
    for child in descendants:
        try:
            if not child.is_running():
                continue
            try:
                if os.getpgid(child.pid) == pgid:
                    continue  # group-kill already covers it
            except OSError:  # ProcessLookupError / PermissionError included
                pass
            child.kill()
        except Exception:
            continue


def _leader_is_ours(pgid, expected_start) -> bool:
    """The setsid group leader's PID == its PGID.  Confirm it is still the process we
    spawned before signalling the whole group, so a recycled PID/PGID can never take
    down an unrelated process group (#43044).  The baseline and the current reading
    come from the same host at different times, so they go through the drift-tolerant
    fingerprint comparator — same-host readings drift ~1 s on macOS (#117505), and
    exact equality made the guard refuse to kill live, legitimately-owned groups.
    When no baseline was captured, or the current reading is unreadable, keep the
    legacy best-effort behaviour rather than refusing to kill: only a LIVE leader with
    a different start time proves recycling."""
    if pgid is None:
        return False
    if expected_start is None:
        return True
    from gateway.status import get_process_start_time, start_time_fingerprints_match
    try:
        current = get_process_start_time(pgid)
    except Exception:
        return True
    if current is None:
        # Unreadable while alive: best effort. Gone: POSIX never reuses a PGID while any
        # member of the group lives, so the group (if it still exists) is ours and its
        # reparented grandchildren still need the signal; an empty group is just ESRCH.
        return True
    try:
        return start_time_fingerprints_match(expected_start, current)
    except (TypeError, ValueError):  # junk fingerprints: best-effort, never break signalling
        return True


def _kill_process_group_posix(proc, *, fast_poll: bool = False) -> None:
    """TERM the group, wait, KILL, then sweep setsid escapees. Descendants are
    snapshotted BEFORE the first signal — once the wrapper dies they reparent to
    init — and we wait on the group, not the wrapper, which can exit before
    grandchildren under load. POSIX-only (_IS_WINDOWS handled by the caller).
    PID-reuse guard (#43044): the group is only signalled while its leader's start
    time still matches the spawn-time baseline — a recycled PGID is never killed."""
    pending = _start_posix_group_term(proc)
    if pending is not None:
        _finish_posix_group_kills([pending], fast_poll=fast_poll)


def _force_kill_group_posix(proc) -> None:
    """SIGKILL the group and its leader with no TERM grace or wait (hard exit)."""
    with contextlib.suppress(OSError):
        pgid = getattr(proc, "_hermes_pgid", None) or os.getpgid(proc.pid)
        # PID-reuse guard (#43044): never SIGKILL a group whose leader's start time
        # no longer matches the spawn-time baseline — the PGID may have been recycled
        # onto an unrelated process group. Comparison is drift-tolerant (#117505);
        # without a baseline keep the legacy best-effort behaviour.
        if pgid != os.getpgrp() and _leader_is_ours(pgid, getattr(proc, "_hermes_pgid_start", None)):
            os.killpg(pgid, signal.SIGKILL)  # windows-footgun: ok — POSIX only (callers handle _IS_WINDOWS)
    with contextlib.suppress(OSError):
        proc.kill()


def _kill_known_pids(proc, descendants) -> None:
    """KILL the wrapper and its snapshotted descendants by PID (idempotent on zombies)."""
    for target in (proc, *descendants):
        with contextlib.suppress(Exception):
            target.kill()


def _kill_process_windows(proc) -> None:
    """Identity-checked terminate (start time guards against PID reuse), else kill."""
    try:
        from gateway.status import get_process_start_time, terminate_pid
        terminate_pid(proc.pid, force=True, expected_start_time=get_process_start_time(proc.pid))
    except Exception:
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        proc.wait(timeout=2.0)


# --- Foreground cgroup isolation for gateway-spawned local commands -----------------
# #70716 isolates *background* executors in a transient systemd scope. A foreground
# command still runs inside the gateway's own cgroup, so a memory-heavy foreground
# build/test can push that cgroup past MemoryHigh/MemoryMax and let systemd-oomd kill the
# whole messaging control plane — the same failure domain the background fix closed.
_FOREGROUND_SCOPE_PREFIX = "hermes-fg"


_FOREGROUND_DEGRADED_CONSEQUENCE = (
    "foreground commands share the gateway cgroup, so a memory-heavy one can take the "
    "messaging control plane down with it. Give this user a session bus "
    "(`loginctl enable-linger <user>`) or install systemd-run.")
_foreground_degraded_warned = False
# Set once this process wraps a foreground command; gates the exit-time sweep below.
_foreground_scope_issued = False


def _warn_foreground_scope_degraded(detail: str) -> None:
    """Report degraded foreground isolation once per process.

    Separate flag from ``systemd_scope._warn_scope_degraded_once`` on purpose: that one
    is a topic-level latch shared by cron/worker dispatch, and a condition there would
    otherwise silence this one entirely.
    """
    global _foreground_degraded_warned
    if _foreground_degraded_warned:
        return
    _foreground_degraded_warned = True
    logger.warning("%s; %s", detail, _FOREGROUND_DEGRADED_CONSEQUENCE)


def _foreground_scope_argv(args: list[str], run_env: dict) -> "tuple[list[str], str | None, dict]":
    """Wrap *args* in a transient ``systemd-run --user --scope`` when this process is the
    supervised gateway on Linux.

    Returns ``(argv, unit_name, run_env)``. The environment is completed with the user-bus
    variables on the scoped path only — the availability probe derives them
    (``systemd_user_bus_env``) so a system-level unit without login variables can still
    reach the manager, and a later spawn that skipped them would fail where the probe
    succeeded. Every helper used here fails closed, so a fallback leaves the command
    unwrapped (``unit_name is None``).
    """
    if _IS_WINDOWS:
        return args, None, run_env
    # Same gate and order as ``restart_safe_gateway_child_argv``: only a systemd-managed
    # gateway has a user manager to scope into (an s6/Docker supervised gateway has none and
    # must not warn), and the free env check runs before the gateway-identity probe.
    if not (systemd_scope._IS_LINUX and os.environ.get("INVOCATION_ID")):
        return args, None, run_env
    if not systemd_scope._is_supervised_gateway_process():
        return args, None, run_env
    # Past this point the command is *meant* to be isolated, so every fallback is a
    # degraded failure domain and must be reported (once), not silently degraded.
    if not systemd_scope._systemd_run_user_scope_available():
        _warn_foreground_scope_degraded("systemd-run --user --scope is unavailable")
        return args, None, run_env
    # The probe verdict is cached; a user bus lost since then would make systemd-run fail
    # before the command runs (cron's ``scoped_spawn_lost_user_bus`` race). Run it unwrapped.
    # Re-derive without an inherited address, or that stale value would pass for a live bus.
    probe_env = dict(run_env)
    probe_env.pop("DBUS_SESSION_BUS_ADDRESS", None)
    bus_env = systemd_scope.systemd_user_bus_env(probe_env)
    if "DBUS_SESSION_BUS_ADDRESS" not in bus_env:
        _warn_foreground_scope_degraded("user D-Bus session is gone")
        return args, None, run_env
    # systemd-run needs the user bus, but the command must keep the bus _make_run_env chose
    # (the Bot Desktop's private Xfce bus, #125830), so re-apply it inside the scope.
    own_bus = run_env.get("DBUS_SESSION_BUS_ADDRESS")
    inner = args
    if own_bus and own_bus != bus_env["DBUS_SESSION_BUS_ADDRESS"]:
        inner = ["env", f"DBUS_SESSION_BUS_ADDRESS={own_bus}", *args]
    # Random, not a counter: a scope leaked past a restart must not collide with a later
    # gateway that reuses the same PID ("Unit ... already exists").
    suffix = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    # Own cgroup, no worker MemoryMax. When the whole host runs out of memory the cgroup alone
    # does not protect the gateway; the raised OOM score the builder adds does (#170213).
    scoped = systemd_scope._build_systemd_scope_argv(inner, unit_suffix=suffix, prefix=_FOREGROUND_SCOPE_PREFIX,
                                                     memory_max=False)
    if scoped == inner:
        _warn_foreground_scope_degraded("no systemd-run wrapper could be built")
        return args, None, run_env
    global _foreground_scope_issued
    _foreground_scope_issued = True
    return scoped, f"{_FOREGROUND_SCOPE_PREFIX}-{suffix}.scope", bus_env


def foreground_scope_pid(unit_name: str) -> int | None:
    """The gateway PID encoded in a foreground scope's name, or ``None`` if it is not one."""
    prefix = f"{_FOREGROUND_SCOPE_PREFIX}-"
    if not unit_name.startswith(prefix) or not unit_name.endswith(".scope"):
        return None
    head = unit_name[len(prefix) : -len(".scope")].split("-", 1)[0]
    return int(head) if head.isdigit() else None


def sweep_dead_foreground_scopes() -> int:
    """Stop every loaded foreground scope whose gateway PID is gone; returns how many.

    The ExecStopPost half of #70716. It enumerates the units instead of deriving the PID
    from the gateway's record: a record is not proof of a crash (a concurrent status read
    can clean a stale one, and a ``--replace`` unlink no-ops when it already names the new
    process), while the PID embedded in each unit name says exactly which gateway issued
    it — so a live gateway keeps its scopes by construction rather than by timing. Best
    effort: an unreachable manager or an unnameable unit means no stop, and enqueuing a
    stop is not proof the scope is gone.
    """
    swept = 0
    for unit in systemd_scope.list_systemd_user_scope_units(f"{_FOREGROUND_SCOPE_PREFIX}-*.scope"):
        pid = foreground_scope_pid(unit)
        if pid is None or _pid_exists(pid):
            continue
        if systemd_scope._stop_systemd_unit(unit, no_block=True):
            swept += 1
    return swept


def stop_foreground_scopes() -> None:
    """Stop this process's foreground scopes at host exit, once any was issued.

    The PID stays in the glob, so profiles sharing one user manager never stop each
    other's commands, and a glob that matches nothing is a no-op (``systemctl stop``
    exits 0). A dead gateway's scopes are swept by ``sweep_dead_foreground_scopes``.
    The stop is enqueued, not awaited: a SIGTERM-ignoring escapee must not hold gateway
    shutdown for the stop job's timeout.
    """
    if not _foreground_scope_issued:
        return
    systemd_scope._stop_systemd_unit(f"{_FOREGROUND_SCOPE_PREFIX}-{os.getpid()}-*.scope", no_block=True)


class HostEnvShell(BaseEnvironment):
    """A shell whose processes start with this host's terminal environment (``_make_run_env``): what that
    resolves per command (the profile's, the session's, declared secrets) stays out of its snapshot."""

    _profile_scoped_passthrough = True

    def _additional_profile_scoped_passthrough_names(self) -> tuple[str, ...]:
        """First-party ``BUZZ_*`` names present in the env, excluded from the shared
        session snapshot. env_passthrough can never list them (it refuses blocklisted
        names), so under a multiplexed gateway profile A's BUZZ_PRIVATE_KEY would land
        in the snapshot and be sourced by profile B. Prefix-only and monotonic on
        purpose: conservative even when the context-gated carve-out is inactive."""
        merged = dict(os.environ | self.env)
        return tuple(sorted(
            name for name in merged
            if isinstance(name, str) and _matches_terminal_first_party_prefix(name)))

    @staticmethod
    def _declared_secret_names() -> tuple[frozenset[str], frozenset[str]]:
        """Upper-folded ``(declared, numbered)``: the config-declared key holders, secret-source bootstrap tokens,
        plugin strip keys and plugin secrets, and those of them that a numbered suffix matches too."""
        numbered = _home_declared_key_env() | _bootstrap_token_env_now()
        withheld = _plugin_terminal_env_strip_folded() | numbered
        # The profile-suffixed spelling of a withheld name is withheld with it (``_filter_secret_env``).
        return withheld | _profile_suffixed(withheld) | plugin_secret_env(), numbered

    def _snapshot_excluded_passthrough_names(self) -> tuple[str, ...]:
        """Plus the plugins' session env names: each command gets its own session's values. Plus
        :meth:`_declared_secret_names`: a key the snapshot captured before its declaration (or the
        plugin's registration) stays out."""
        # These names match in any case, and the declared ones and the tokens with a numbered
        # suffix too (``_filter_secret_env``, ``_is_provider_env_blocklisted``), so every such
        # spelling the env or the captured shell state holds is excluded: a login profile may
        # export its own spelling.
        folded, registered = self._declared_secret_names()
        live = {n for n in self._captured_env_names()
                if n.upper() in folded or _NUMBERED_SIBLING_RE.sub("", n.upper()) in registered}
        declared = (n for n in folded | live if _SHELL_ENV_NAME_RE.fullmatch(n))
        return tuple(sorted({*super()._snapshot_excluded_passthrough_names(), *session_env_names(), *declared}))

    def _captured_env_names(self) -> set[str]:
        """Every env name the host knows this terminal's commands may get: the process and backend env."""
        return {n for n in (*os.environ, *(getattr(self, "env", None) or {})) if isinstance(n, str)}  # no env on __new__ doubles


class LocalEnvironment(HostEnvShell):
    """Run commands directly on the host: every execute() spawns a fresh bash;
    the session snapshot preserves exported env vars across calls (unless
    ``persistent=False``); CWD persists via the stdout marker."""

    _passwordless_sudo_probe_supported = True
    # Commands run on the Hermes host itself — controller-side platform behavior
    # (macOS TCC pruning, etc.) legitimately applies here.
    is_local = True
    # A subclass that confines its commands (a sandbox) sets this False: see BaseEnvironment.
    uses_host_filesystem = True

    def _captured_env_names(self) -> set[str]:
        """Plus the secret exports handed off between commands and the exports in the snapshot files they source."""
        names = super()._captured_env_names()
        if (handoff := getattr(self, "_secret_handoff", None)) is not None:
            names |= handoff.names()
        for path in self._shell_state_paths() if getattr(self, "_snapshot_path", None) else ():
            try:
                with open(path, "rb") as snapshot:
                    names.update(m.decode("ascii") for m in _SNAPSHOT_EXPORT_NAME_RE.findall(snapshot.read()))
            except OSError:
                continue
        return {n for n in names if isinstance(n, str)}

    def __init__(self, cwd: str = "", timeout: int = 60, env: dict | None = None, persistent: bool = True):
        super().__init__(cwd=_resolve_local_initial_cwd(cwd), timeout=timeout, env=env, persist_env=persistent)
        self._secret_handoff = SecretHandoff()
        self._session_init_lock = threading.Lock()
        self._init_context = contextvars.copy_context()
        # On Windows, defer Git Bash login-shell snapshot creation until the first shell command
        # executes so native file tools (read_file, search_files, write_file, patch) never pay
        # multi-second Git Bash startup when no shell command is needed.
        self._session_initialized = not _IS_WINDOWS
        if not _IS_WINDOWS:
            self.init_session()

    def init_session(self):
        self._init_session_impl(move_session=True)

    def _init_session_impl(self, *, move_session: bool = True):
        super()._init_session_impl(move_session=move_session)
        if getattr(self, "_init_session_transient_result", None) is None:
            self._session_initialized = True

    def _acquire_session_init_lock(self, lock: threading.Lock) -> dict | None:
        """Acquire *lock* while honoring interrupts; None means acquired. No deadline of its own:
        the holder is bounded by ``_snapshot_timeout`` plus the non-login probe."""
        while not is_interrupted():
            if lock.acquire(timeout=0.05):
                return None
        return {"output": "[Command interrupted]", "returncode": 130, "hermes_interrupted": True}

    def _run_deferred_init(self) -> dict | None:
        ctx = getattr(self, "_init_context", None)
        if ctx is not None:
            run_ctx = ctx.copy()
            # Always bind the caller's acting_for_tid (including None) so a plain caller
            # never inherits a stale worker's interrupt target captured at construction.
            run_ctx.run(acting_for_tid.set, acting_for_tid.get())
            run_ctx.run(self._init_session_impl, move_session=False)
        else:
            self._init_session_impl(move_session=False)
        return getattr(self, "_init_session_transient_result", None)

    def _prepare_to_execute(self) -> dict | None:
        if getattr(self, "_session_initialized", True) or self._snapshot_ready:
            self._session_initialized = True
            return None
        lock = getattr(self, "_session_init_lock", None)
        if lock is None:
            return self._run_deferred_init()
        early = self._acquire_session_init_lock(lock)
        if early is not None:
            return early
        try:
            if not self._session_initialized and not self._snapshot_ready:
                return self._run_deferred_init()
            self._session_initialized = True
            return None
        finally:
            lock.release()

    def _secret_dump_args(self) -> dict:
        """Secret exports leave the snapshot file through a pipe ``_run_bash`` hands the shell and
        reach the next command as process env (``local_secret_handoff``, #62336). The script names
        the pipe by a per-session token; ``_run_bash`` swaps in the fd number it opened. Windows has
        no ``pass_fds``, so Git Bash keeps the on-disk snapshot as it was."""
        if _IS_WINDOWS or getattr(self, "_secret_handoff", None) is None:
            return {}
        names = (*profile_secret_names(), *self._secret_handoff.names())
        return {"secret_fd": _secret_fd_token(self._session_id), "secret_names": names,
                "secret_gen": _secret_gen_token(self._session_id), "secret_src": _secret_src_token(self._session_id),
                "secret_restore": _secret_restore_token(self._session_id)}

    def get_temp_dir(self) -> str:
        """Shell-safe writable temp dir. Precedence: ``TERMINAL_TEMP_DIR``, TMPDIR/TMP/TEMP
        (Termux has no system temp dir), ``HERMES_HOME/cache/terminal`` (real storage: a
        tmpfs system temp dir fills under Hermes load; pruned by ``cleanup_terminal_temp_cache``),
        ``tempfile.gettempdir()``; backend env before process env so terminal.env
        overrides work. Windows: ``%TEMP%`` often has spaces that break unquoted bash,
        so always the HERMES_HOME cache dir with forward slashes (bash- and Python-valid)."""
        if _IS_WINDOWS:
            for key in ("TERMINAL_TEMP_DIR", "TMPDIR"):
                candidate = self.env.get(key) or os.environ.get(key)
                if candidate and os.path.isabs(candidate) and os.path.isdir(candidate):
                    return Path(candidate).as_posix()
            cache_dir = (_default_terminal_temp_dir()
                         or Path(tempfile.gettempdir()) / "hermes_terminal")
            cache_dir.mkdir(parents=True, exist_ok=True)
            _prune_terminal_temp_once()
            return str(cache_dir).replace("\\", "/")
        def _posix(p: str) -> str:
            return p.rstrip("/") or "/"
        for env_var in ("TERMINAL_TEMP_DIR", "TMPDIR", "TMP", "TEMP"):
            candidate = self.env.get(env_var) or os.environ.get(env_var)
            if candidate and candidate.startswith("/") and (
                    env_var != "TERMINAL_TEMP_DIR" or os.path.isdir(candidate)):
                return _posix(candidate)
        try:
            cache_dir = _default_terminal_temp_dir()
            cache_dir.mkdir(parents=True, exist_ok=True)
            resolved = str(cache_dir)
            if resolved.startswith("/") and os.access(resolved, os.W_OK | os.X_OK):
                _prune_terminal_temp_once()
                return _posix(resolved)
        except Exception:
            pass
        # tempfile's own candidate walk already covers the system temp dir.
        fallback = tempfile.gettempdir()
        return _posix(fallback if fallback.startswith("/") else os.path.abspath(fallback))

    @staticmethod
    def _quote_cwd_for_cd(cwd: str) -> str:
        """Use native paths for Python, but Git Bash-friendly paths for cd."""
        return BaseEnvironment._quote_cwd_for_cd(_windows_to_msys_path(cwd))

    def _quote_shell_path(self, path: str) -> str:
        """Rewrite native/mixed Windows paths before quoting for Git Bash."""
        return _quote_bash_path(path)

    def _usable_cwd(self, cwd: str) -> tuple[str, dict | None]:
        """The directory ``execute`` embeds in the wrapper's ``cd``: ``cwd`` if enterable, else
        what ``_resolve_safe_cwd`` picks. Recovering only ``self.cwd`` (inside ``_run_bash``)
        came too late — the script was already built and exited 126 at ``cd`` on every call —
        and missed the explicit cwd the terminal tool passes from the session record. A real
        fallback (not a benign MSYS→Windows normalization) is returned for ``execute`` to report,
        because relative paths now resolve somewhere the model did not ask for.

        A relative or ``~`` cwd is checked where bash's ``cd`` resolves it (``self.cwd``, the
        Popen cwd; ``$HOME``), not against this process's cwd, and kept as written when usable."""
        resolved = os.path.expanduser(cwd)
        if resolved and not os.path.isabs(_msys_to_windows_path(resolved)):
            resolved = os.path.join(self.cwd, resolved)
        safe_cwd = _resolve_safe_cwd(resolved)
        if safe_cwd == resolved or safe_cwd == _msys_to_windows_path(resolved):
            return (cwd if resolved != cwd else safe_cwd), None
        return safe_cwd, {"requested": cwd, "used": safe_cwd}

    def _spawn_cwd(self) -> str:
        """A directory bash can be spawned in: ``self.cwd``, or a usable ancestor if it vanished
        (e.g. a command ``rm -rf``'d its own cwd) — otherwise Popen raises before bash starts
        (#17558). Never stored: the wrapper's ``cd`` decides where the command runs, and only
        ``execute(allow_cwd_fallback=True)`` may move it (the cwd marker then heals ``self.cwd``).
        Persisting the swap here made file operations resolve relative paths against the ancestor
        and read a different file. On Windows ``_resolve_safe_cwd`` also normalises ``/c/...``."""
        return _resolve_safe_cwd(self.cwd)

    def _launch_prefix(self, launch: HostLaunch) -> tuple[str, ...]:
        return ()

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120,
                  stdin_data: str | None = None) -> subprocess.Popen:
        bash = _find_bash()
        run_env = _make_run_env(self.env)
        handoff = getattr(self, "_secret_handoff", None)  # absent on bare test doubles (__new__)
        session_id = getattr(self, "_session_id", "")
        token = _secret_fd_token(session_id)
        secret_fd, source_fd, restore_fd, secret_reader = -1, -1, -1, None
        if handoff is not None and token in cmd_string:
            # This session's secret exports ride the command's own env, never the snapshot file;
            # the dump writes the new set to the pipe (``local_secret_handoff``, #62336). Names the
            # wrapper save/restores (declared key holders, profile passthrough) take the run env's
            # value, exactly as when the snapshot carried them, so a scrubbed key stays scrubbed.
            if not login:
                source_fd, restore_fd = handoff.open_source(
                    self._shell_state_paths(), skip=self._snapshot_excluded_passthrough_names())
                cmd_string = (cmd_string.replace(_secret_src_token(session_id), str(source_fd))
                              .replace(_secret_restore_token(session_id), str(restore_fd)))
            generation = handoff.new_generation()
            secret_fd, secret_reader = handoff.start_reader(self._snapshot_write_path(login), generation)
            cmd_string = cmd_string.replace(token, str(secret_fd)).replace(_secret_gen_token(session_id), generation)
        # Login invocations (init_session's env snapshot) source the user's rc /
        # custom init files so nvm/asdf/pyenv land on PATH in the snapshot; then the
        # spawn env's dirs a resetting profile dropped are re-appended (#56634).
        if login:
            cmd_string = _append_dropped_path_entries(cmd_string, run_env.get("PATH", ""))
            cmd_string = _prepend_shell_init(cmd_string, _resolve_shell_init_files())
        command_file = None
        try:
            # Git Bash can silently truncate -c at 8,186 Unicode code points.
            # Leave some headroom and count the complete script, including login init.
            if _IS_WINDOWS and len(cmd_string) > 8_000:
                command_file, cmd_string = _stage_bash_command(cmd_string, self.get_temp_dir())
            spawn_cwd = self._spawn_cwd()
            sandbox = self._launch_prefix(HostLaunch(spawn_cwd, "login" if login else "command", secret_fd >= 0))
            shell = [bash, *bash_argv(cmd_string, login)[1:]]
            # Off argv: a `pkill -f`/`pgrep -f` in the command would match (and kill) this shell. Git Bash ships
            # neither, and a plugin sandbox may start the shell with a cleared environment: both keep argv.
            if not _IS_WINDOWS and not sandbox:
                shell = [bash, *bash_env_argv(login)[1:]]
                run_env[COMMAND_ENV_VAR] = cmd_string
            args = [*agent_job_prefix(cmd_string), *sandbox, *shell]
            # Not spawn_owned: an awaited command needs no spawn-ledger entry; own_process_groups below hands
            # its group to the owner-death supervisor and _wait_for_process releases it.
            # Foreground parity with the background scope: an OOM/limit breach inside the
            # command must not take the gateway cgroup (and the messaging control plane)
            # down with it. See #70716.
            scoped_args, scope_unit, run_env = _foreground_scope_argv(args, run_env)
            proc = subprocess.Popen(
                scoped_args, text=True, env=run_env, encoding="utf-8", errors="replace",
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
                # detached-spawn: ok — owned via own_process_groups right below
                start_new_session=True, cwd=spawn_cwd,
                pass_fds=tuple(fd for fd in (secret_fd, source_fd, restore_fd) if fd >= 0),
                creationflags=windows_hide_flags() if _IS_WINDOWS else 0)
        except BaseException:  # a ValueError/KeyboardInterrupt from Popen strands the file too
            if command_file is not None:
                with contextlib.suppress(OSError):
                    os.unlink(command_file)
            raise
        finally:
            for fd in (secret_fd, source_fd, restore_fd):
                if fd >= 0:
                    os.close(fd)  # the child holds its copy; the reader sees EOF once it is gone
        proc._hermes_command_file = command_file
        proc._hermes_secret_reader = secret_reader
        if not _IS_WINDOWS:
            # The command dies with this process however it dies: a SIGKILLed / OOM-killed host left a
            # running `npm run dev` or `sleep` on init. Released once the wait returns (see below).
            own_process_groups([proc.pid])
            # start_new_session: the group is the leader's pid by construction (a getpgid read-back
            # fails on macOS once a fast `cmd &` wrapper has exited, losing the group).
            proc._hermes_owned_pgid = proc._hermes_pgid = proc.pid
            # Record the group leader's start-time fingerprint so _kill_process can
            # detect PID/PGID recycling before signalling the group (#43044). The
            # psutil fallback in get_process_start_time captures a baseline on every
            # platform, macOS included.
            from gateway.status import get_process_start_time
            proc._hermes_pgid_start = get_process_start_time(proc.pid)
        if scope_unit:
            proc._hermes_scope_unit = scope_unit
        if stdin_data is not None:
            _pipe_stdin(proc, stdin_data)
        return proc

    def _wait_for_process(self, proc, *args, **kwargs) -> dict:
        """Base wait, then hand the command's group back from the owner-death supervisor: once the
        command returned, what it left running in the background (`server &`) is not ours to kill,
        exactly as on a graceful exit. A command that yielded to background took the group with it
        (``ProcessRegistry.adopt_local`` clears ``_hermes_owned_pgid``). The secret hand-off reader
        is joined first, so the next command sees what this one exported."""
        try:
            return super()._wait_for_process(proc, *args, **kwargs)
        finally:
            # A failed shell startup may never have evaluated its unlink prefix.
            command_file = getattr(proc, "_hermes_command_file", None)
            if command_file is not None and proc.poll() is not None:
                with contextlib.suppress(OSError):
                    os.unlink(command_file)
            if (reader := getattr(proc, "_hermes_secret_reader", None)) is not None:
                reader.join(timeout=2)
            if (owned_pgid := getattr(proc, "_hermes_owned_pgid", None)) is not None:
                proc._hermes_owned_pgid = None
                release_process_groups([owned_pgid])

    def _spawn_long_lived(self, argv: list[str], child_env: dict | None) -> subprocess.Popen:
        """A long-lived process on this host: the same run environment as a command, owned so it and
        its group die with Hermes however Hermes dies (``spawn_owned``), stdin/stdout as byte pipes.
        ``_stop_long_lived`` kills the group and releases it."""
        from hermes_cli.process_identity import spawn_owned
        cwd = self.cwd
        prefix = self._launch_prefix(HostLaunch(cwd, "service", False))
        proc = spawn_owned(  # windows-footgun: ok — argv list, no shell; group kill gated on _IS_WINDOWS
            [*prefix, *argv], purpose="long-lived environment process",
            env=_make_run_env({**self.env, **(child_env or {})}), cwd=cwd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            **({"creationflags": windows_hide_flags()} if _IS_WINDOWS else {}))
        if not _IS_WINDOWS:
            # spawn_owned starts a new session, so the group is the leader's pid by construction.
            # Never read back with getpgid: a leader that already exited (a fast `cmd &; exit`) has
            # no pgid on macOS, and the stop could then never reach the descendants it left behind.
            proc._hermes_pgid = proc._hermes_owned_pgid = proc.pid
        return proc

    def _start_graceful_kill(self, proc):
        """Send SIGTERM without waiting so exit cleanup can share one grace window across all live
        commands. Falls back to inline ``_kill_process`` on Windows or if ``_kill_process`` was overridden."""
        if _IS_WINDOWS or getattr(self._kill_process, "__func__", None) is not LocalEnvironment._kill_process:
            self._kill_process(proc)
            return None
        try:
            pending = _start_posix_group_term(proc)
        except Exception as exc:
            with contextlib.suppress(Exception):
                proc.kill()
            _stop_foreground_scope_unit(proc)
            if not isinstance(exc, OSError):
                raise
            return None
        if pending is None:
            _stop_foreground_scope_unit(proc)
        return pending

    def _kill_process(self, proc):
        """Kill the entire process group (all children), then the transient scope that
        held them: a double-forked descendant reparented to init still dies with its
        cgroup when the wrapper's group no longer covers it. The scope is stopped only
        after the parent was signalled (tools/AGENTS.md teardown order), and still when the
        group kill raised something that is not an ``OSError`` — a leaked transient unit
        outlives the command. See #70716."""
        try:
            (_kill_process_windows if _IS_WINDOWS else _kill_process_group_posix)(proc)
        except Exception as exc:
            with contextlib.suppress(Exception):
                proc.kill()
            if not isinstance(exc, OSError):  # ProcessLookupError / PermissionError are expected
                raise
        finally:
            _stop_foreground_scope_unit(proc)

    def _force_kill_process(self, proc):
        """SIGKILL the whole group with no TERM grace or wait: the caller os._exit()s next."""
        if _IS_WINDOWS:  # already a forced tree kill
            return self._kill_process(proc)
        _force_kill_group_posix(proc)
        unit = getattr(proc, "_hermes_scope_unit", None)
        systemctl = shutil.which("systemctl") if unit else None
        if systemctl:
            # A setsid escapee lives in the scope, not the gateway cgroup, so the gateway
            # unit's KillMode no longer reaps it. Fire-and-forget: no wait before os._exit().
            with contextlib.suppress(OSError):
                subprocess.Popen(
                    [systemctl, "--user", "--no-block", "kill", "--signal=SIGKILL", unit],
                    env=systemd_scope.systemd_user_bus_env(), stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _parse_cwd_marker(self, result: dict):
        """Base semantics plus: Git Bash ``pwd -P`` emits MSYS form on Windows —
        normalize to native and require the dir to exist, else ``_run_bash`` would
        warn every command. A stale path is not an observation, so ``cwd_observed``
        is dropped and ``self.cwd`` keeps its value."""
        super()._parse_cwd_marker(result)
        if result.get("cwd_observed"):
            normalized = _msys_to_windows_path(result["cwd"])
            if normalized and os.path.isdir(normalized):
                result["cwd"] = normalized
            else:
                result.pop("cwd_observed", None)
                result.pop("cwd", None)

    def cleanup(self):
        """Clean up temp files, including orphaned atomic-write snapshots
        (``snap.tmp.<bashpid>``) a failed/interrupted mv could leave behind, after stopping every
        long-lived process this environment started."""
        self.stop_all_processes()
        # See #38249.
        import glob
        try:
            # Delegated children's per-task snapshots (``_task_snapshot_path``) and their temps.
            stale = glob.glob(f"{self._snapshot_path}.tmp.*") + glob.glob(f"{self._snapshot_path[:-3]}-*.sh*")
        except Exception:
            stale = []
        for f in (self._snapshot_path, self._cwd_file, *stale):
            with contextlib.suppress(OSError):
                os.unlink(f)
        if (handoff := getattr(self, "_secret_handoff", None)) is not None:
            handoff.forget()
