"""Child-process environment for execute_code: env scrubbing, interpreter and cwd resolution.

Both the per-call remote path and the local session kernel build their child
env through ``_build_child_env`` so the security rules (secret scrubbing,
PYTHONPATH hygiene, UTF-8 forcing, TZ) cannot drift between them.
"""

import logging
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict

from agent.runtime_cwd import process_cwd, scope_terminal_cwd
from agent.session_client_env import TOOL_ENV, listed_tool_names, tool_env, toolchain_environ
from agent.turn_lineage import mark_turn_child_env
from hermes_cli import vault_env_names
from hermes_cli.profile_env import is_global_env
from hermes_constants import get_hermes_home
from pm.environments import site_import_paths, site_packages
from pm.user_facing import git_path_for_children
from session_rules.local_create import is_secret_env_name
from terminal_backends.local_env_policy import (
    _bootstrap_token_env_now, _is_always_strip, _plugin_terminal_env_strip_folded)
from terminal_backends.local import routed_terminal_base
from terminal_backends.plugin_secret_env import plugin_secret_env
from terminal_backends.workspace_paths import _TERMINAL_CWD_SENTINELS, _registered_task_cwd_override
from tools.terminal_tool import tool_session_cwd

# Logger name kept as the origin module's so existing log expectations hold.
logger = logging.getLogger("tools.code_execution_tool")

_IS_WINDOWS = platform.system() == "Windows"

# Scrub order: secret-substring block first; whatever is left must match a safe
# prefix, the exact-name HERMES_ allowlist, or (Windows) an OS-essential name.
# The broad "HERMES_" prefix is deliberately NOT safe — it leaked config vars
# without a secret substring (HERMES_BASE_URL, HERMES_KANBAN_DB, *_WEBHOOK).
# HERMES_RPC_SOCKET / HERMES_RPC_DIR / TZ / HOME are injected after scrubbing.
_SAFE_ENV_PREFIXES = ("PATH", "HOME", "USER", "LANG", "LC_", "TERM", "TMPDIR", "TMP", "TEMP", "SHELL",
                      "LOGNAME", "XDG_", "PYTHONPATH", "VIRTUAL_ENV", "CONDA")

# The prefixes also admit an operator's own names (``USER_PASS``, ``HOME_DB_URL``), so a password suffix
# or a database URL with a password in it still withholds one. A bare "PASS" substring would hit
# COMPASS_DIR (session_rules.local_create); other URL schemes stay, a package index may need its login.
# The password is the login's (clients accept a raw ``@`` in the user name and ``/?#`` or a space in the
# password, so only a port or a list of hosts after the ``:`` rules one out) or a query field's (MySQL
# numbers them for multi-factor logins: ``password1=``). SQL Server
# puts ``;name=value`` settings right after the host, where an ``@`` belongs to a setting and not to a login.
_DB_URL_PASSWORD_RE = re.compile(
    r"[\s\"']*(?:(?:jdbc|r2dbcs?):(?:[\w-]+:)?)?"
    r"(?:postgres(?:ql)?|postgis|cockroachdb|mysql2?|mariadb|mssql|(?P<settings>sqlserver)|oracle|clickhouse|mongodb|rediss?|amqps?)"
    r"(?:[+:][\w.-]+)*://(?:(?(settings)(?![^:;/?#@\s]*(?::\d+)?;[\w\s]+=))"
    r"[^:/?#\[\s]*:(?!\d+(?:,[^/?#@\s]*)?(?:[/?#]|['\"]?[;,]?\s))[^\r\n]+@"
    r"|[^\r\n]*[?&;]\s*\w*(?:password|passwd|pwd)\d*\s*=[ \t]*[^&;\s])", re.IGNORECASE)

# Non-secret runtime-location flags that repo-root modules a sandbox script
# imports may read at import time. HERMES_DELEGATED_CHILD_CONTEXT must ride
# along or a child that imports Hermes code loses the Kanban mutation guard
# while still inheriting HERMES_HOME. HERMES_CRON_SCRIPT (agent.session_client_env)
# likewise keeps `hermes kanban` from taking a scheduled job for a person.
_HERMES_CHILD_ALLOWED = frozenset({
    "HERMES_HOME", "HERMES_PROFILE", "HERMES_CONFIG", "HERMES_ENV", "HERMES_DELEGATED_CHILD_CONTEXT",
    "HERMES_CRON_SCRIPT",
})

# Windows-only: without these the CRT itself fails — socket.socket() raises
# WinError 10106 (Winsock can't find mswsock.dll) and subprocess can't resolve
# cmd.exe. Well-known OS paths, not secrets; the substring block still runs.
_WINDOWS_ESSENTIAL_ENV_VARS = frozenset({
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "OS",
    "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS", "PUBLIC", "ALLUSERSPROFILE",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432",
    "APPDATA", "LOCALAPPDATA", "USERPROFILE", "USERDOMAIN", "USERNAME",
    "HOMEDRIVE", "HOMEPATH", "COMPUTERNAME",
})

# What the OS, the login session and a toolchain set for every process. A secret source may name them too (a
# helper that ends in ``env`` prints Hermes's own environment back), and a script or the project interpreter
# fails without them, so like ``PATH`` they pass whoever supplies them. Exact names: ``LC_VAULT_VALUE`` is not one.
_RUNTIME_NAMES = frozenset({
    *TOOL_ENV, "TERM", "TERMINFO", "TERMINFO_DIRS", "TERM_PROGRAM", "LOGNAME", "TMP", "TEMP", "LANGUAGE",
    "LC_ADDRESS", "LC_COLLATE", "LC_CTYPE", "LC_IDENTIFICATION", "LC_MEASUREMENT", "LC_MESSAGES",
    "LC_MONETARY", "LC_NAME", "LC_NUMERIC", "LC_PAPER", "LC_TELEPHONE", "LC_TIME",
    "XDG_CACHE_HOME", "XDG_CONFIG_DIRS", "XDG_CONFIG_HOME", "XDG_CURRENT_DESKTOP", "XDG_DATA_DIRS",
    "XDG_DATA_HOME", "XDG_RUNTIME_DIR", "XDG_SESSION_ID", "XDG_SESSION_TYPE", "XDG_STATE_HOME",
    "HOMEBREW_CELLAR", "HOMEBREW_PREFIX", "HOMEBREW_REPOSITORY",
    "CONDA_DEFAULT_ENV", "CONDA_EXE", "CONDA_PREFIX", "CONDA_PREFIX_1", "CONDA_PYTHON_EXE", "CONDA_SHLVL",
    "NODE_ENV", "NODE_EXTRA_CA_CERTS", "NODE_OPTIONS", "NODE_PATH", "NVM_BIN", "NVM_DIR", "PYENV_ROOT", "PYENV_VERSION",
})


def _holds_password(name: str, value: str) -> bool:
    return name.upper().endswith("_PASS") or _DB_URL_PASSWORD_RE.match(value) is not None


def _process_wide(name: str) -> bool:
    """A process or OS setting (``PATH``, ``HOME``, ``LANG``), never one profile's own value."""
    return is_global_env(name) and not name.startswith("TERMINAL_")  # those are the launch profile's settings


def _vault_names() -> set[str]:
    """Upper-folded names the bound profile's external secret sources supply, also those whose value the
    shell or ``.env`` had already set: naming a variable in a vault marks it secret, whichever copy won."""
    return {name.upper() for name in vault_env_names.supplied(get_hermes_home())}


def _runtime_setting(name: str, is_windows: bool) -> bool:
    """A name that keeps reaching the child although a secret source supplies it too."""
    return (_process_wide(name) or name in _RUNTIME_NAMES or name in _HERMES_CHILD_ALLOWED
            or (is_windows and name.upper() in _WINDOWS_ESSENTIAL_ENV_VARS))


def _client_toolchain() -> frozenset[str]:
    """The names a local session's client opts in. Its built-in prefixes (``CONDA_``, ``NODE_``) also collect
    an operator's own ``CONDA_PASS``; a password passes only under a name its config lists."""
    listed = listed_tool_names()
    return frozenset(name for name, value in tool_env().items() if name in listed or not _holds_password(name, value))


def _scrub_child_env(source_env, is_passthrough=None, is_windows=None, toolchain=frozenset()):
    """Produce the scrubbed child-process env for execute_code.

    Rules, in order: (1) passthrough vars (skill/config-declared) resolve
    through the active profile secret scope — an absent scoped value is
    omitted; (2) secret-substring, Tier-1 (``_is_always_strip``) and
    plugin-secret names are blocked; (3) safe prefixes pass
    unless the variable holds a password (``_holds_password``), as do a local
    session's client ``toolchain`` names (``_client_toolchain``: NVM_DIR, GOPATH...);
    (4) operational HERMES_* pass by exact name; (5) on Windows the
    OS-essential allowlist passes by exact name. A name (3) to (5) would pass is still
    withheld when an external secret source supplies that name, ``_runtime_setting`` names excepted.
    """
    try:
        from terminal_backends.env_passthrough import is_env_passthrough, resolve_passthrough_value, scoped_passthrough_additions
    except Exception:
        is_env_passthrough = lambda _: False
        resolve_passthrough_value = lambda _name, _fallback: None
        scoped_passthrough_additions = lambda _present: {}
    if is_passthrough is None:
        is_passthrough = is_env_passthrough
    if is_windows is None:
        is_windows = _IS_WINDOWS
    scrubbed = {}
    # Plugin-declared credential names (``strip_env_keys``, provider ``secret_env_vars``) never reach
    # the child, passthrough included — the terminal scrub applies the same rule, in any case.
    strip = _plugin_terminal_env_strip_folded()
    # Secret-source bootstrap tokens by the name the bound profile's config gives them
    # (``VAULT_SESSION``): the frozen Tier-1 set knows only the default names.
    bootstrap = _bootstrap_token_env_now()
    # A plugin's own secrets, whatever their names look like; passthrough still admits one, as in the terminal.
    plugin_secrets = plugin_secret_env()
    vault, _withheld_vault = _vault_names(), []
    # Non-secret HERMES_* vars no allowlist admits are dropped on purpose; a script importing a
    # repo module that reads one would see it silently unset — log the drop, point at the opt-in.
    _dropped_hermes = []
    for k, v in source_env.items():
        if k.upper() in strip:
            continue
        if is_passthrough(k):
            resolved = resolve_passthrough_value(k, v)
            if resolved is not None:
                scrubbed[k] = resolved
            continue
        # Tier 1 too: names with no secret-looking part (OP_SESSION, OP_CONNECT_HOST) would
        # otherwise ride in as a local session's opted-in toolchain names.
        if is_secret_env_name(k) or _is_always_strip(k) or k.upper() in bootstrap or k.upper() in plugin_secrets:
            continue
        if ((k.startswith(_SAFE_ENV_PREFIXES) and not _holds_password(k, v)) or k in toolchain
                or k in _HERMES_CHILD_ALLOWED
                or (is_windows and k.upper() in _WINDOWS_ESSENTIAL_ENV_VARS)):
            if k.upper() in vault and not _runtime_setting(k, is_windows):
                _withheld_vault.append(k)
            else:
                scrubbed[k] = v
        elif k.startswith("HERMES_"):
            _dropped_hermes.append(k)
    # Declared names only the bound profile scope holds (a routed profile's own .env / sources
    # never enter the process env) — the loop above sees only names ``source_env`` carries.
    scrubbed.update((k, v) for k, v in scoped_passthrough_additions(scrubbed).items()
                    if is_passthrough(k) and k.upper() not in strip)
    if _withheld_vault:
        # By name: the value may be the shell's or .env's own, so this does not claim where it came from.
        logger.info("execute_code: withheld variable(s) whose name a secret source also supplies: %s. If a script "
                    "needs one, list it in terminal.env_passthrough.", ", ".join(sorted(_withheld_vault)))
    if _dropped_hermes:
        logger.debug(
            "execute_code: dropped %d non-allowlisted HERMES_* var(s) from the "
            "sandbox child env (%s). This is intentional hardening (#27303); if "
            "a sandbox script legitimately needs one, declare it via "
            "env_passthrough in the skill/config so it passes by explicit opt-in.",
            len(_dropped_hermes), ", ".join(sorted(_dropped_hermes)),
        )
    # delegate_task children are marked by a ContextVar, not os.environ, and the sandbox crosses
    # a process boundary: strip dispatcher-owned Kanban vars AFTER the scrub so an explicit
    # passthrough cannot re-grant a delegated child the parent's board mutation capability.
    from agent.delegation_context import (
        DELEGATED_CHILD_ENV_MARKER, delegated_child_subprocess_env,
    )
    scoped = delegated_child_subprocess_env(source_env)
    # Preserve location only when carrying the descendant fence, not for arbitrary
    # non-allowlisted HERMES_* values in otherwise ordinary execution environments.
    if scoped.get(DELEGATED_CHILD_ENV_MARKER):
        for key in (DELEGATED_CHILD_ENV_MARKER, "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"):
            if key in scoped:
                scrubbed[key] = scoped[key]
    return delegated_child_subprocess_env(scrubbed)


def _session_environ() -> dict[str, str]:
    """What this turn's script, interpreter probe and interpreter choice start from: the terminal's own
    base. The process environment is the LAUNCH profile's; for another served profile its ``.env``
    values are dropped and, under multiplex, that profile's own take their place, or a name the scrub
    admits by prefix (and ``CONDA_PREFIX``) would be the launch profile's. The script's and
    the probe's scrub still filters every value. Process-wide names (``PATH``, ``PYTHONPATH``...) stay
    the process's: the terminal completes a profile's partial ``PATH`` afterwards, a script does not,
    and the launcher's ``PYTHONPATH`` carries the packages Hermes's own interpreter runs with."""
    return toolchain_environ({name: os.environ[name] if _process_wide(name) else value
                              for name, value in routed_terminal_base().items()
                              if name in os.environ or not _process_wide(name)})


def _build_child_env(*, rpc_endpoint: str, rpc_token: str, tmpdir: str,
                     child_python: str) -> dict[str, str]:
    """Build the scrubbed child environment both execution paths share."""
    from hermes_constants import apply_scratch_tmp_env, apply_subprocess_home_env, get_hermes_home_override
    # A local session's client toolchain replaces the daemon's PATH / venv, then the whole scrub (secret
    # names, delegated-child restrictions) runs over the merged environment.
    child_env = _scrub_child_env(_session_environ(), toolchain=_client_toolchain())
    if "PATH" in child_env:
        child_env["PATH"] = git_path_for_children(child_env["PATH"])
    # Its subprocesses are this turn's, like a terminal command's (agent.turn_lineage).
    mark_turn_child_env(child_env)
    child_env["HERMES_RPC_SOCKET"] = rpc_endpoint
    child_env["HERMES_RPC_TOKEN"] = rpc_token
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Force UTF-8 stdio and default file encoding: on Windows sys.stdout is bound to the console
    # code page (cp1252) and print("→") raises; harmless under a C/POSIX locale (containers).
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env["PYTHONUTF8"] = "1"
    # Only TZ reaches the child; HERMES_TIMEZONE is an internal setting (and under the multiplexed
    # gateway holds only the default profile's value — hermes_time resolves the routed profile's).
    from hermes_time import get_timezone_name

    _tz_name = get_timezone_name()
    # Windows CPython does not support IANA names in TZ.  Leaving TZ unset
    # preserves the OS-configured local timezone for the child process.
    if _tz_name and not _IS_WINDOWS:
        child_env["TZ"] = _tz_name
    child_env.pop("HERMES_TIMEZONE", None)
    apply_subprocess_home_env(child_env)
    # Multiplexed gateway/Desktop (#110303): the server process env carries the machine-default
    # HERMES_HOME, but this turn runs under a per-profile override (ContextVar bound per turn).
    # The scrub above passed the stale default through; rewrite it so skill scripts see the
    # active profile's home — the same per-turn rewrite apply_subprocess_home_env does for HOME.
    # No override (dedicated per-profile process) → leave the inherited value untouched.
    _home_override = get_hermes_home_override()
    if _home_override:
        child_env["HERMES_HOME"] = _home_override
        apply_scratch_tmp_env(child_env)  # TMPDIR follows the routed home, like HOME does
    # PYTHONPATH: the staging dir (hermes_tools.py) must always be importable even when project
    # mode changes CWD. Hermes's root is added ONLY when the child runs in Hermes's Python env —
    # exposing Hermes's site-packages to an external interpreter can mix incompatible compiled
    # extensions (3.12 NumPy under a 3.9 venv). Inherited Hermes-owned entries are stripped first.
    # Before re-injecting PYTHONPATH, strip Hermes-owned entries that leaked through _scrub_child_env
    # (PYTHONPATH is in _SAFE_ENV_PREFIXES so it passes the scrub). External project interpreters
    # must not inherit Hermes dependencies (#74817). PM's own interpreter, however, can be a
    # bare bundled Python whose dependencies live in the selected generation, not sys.prefix.
    from terminal_backends.local_pythonpath import (
        _strip_hermes_owned_pythonpath, _validated_runtime_venv, _same_path,
    )
    _runtime_path = None
    _packed_sdks: list[str] = []
    if child_python == sys.executable:
        # PYTHONPATH skips .pth files, where bundles list packed SDKs. Read them from the sites the
        # launcher supplied: PM may have selected a newer one that this process hasn't adopted.
        _packed_sdks = [path for entry in child_env.get("PYTHONPATH", "").split(os.pathsep)
                        if entry and os.path.isfile(os.path.join(entry, "_hermes_hpkg.pth"))
                        for path in site_import_paths(Path(entry)) if path.endswith(".hpkg")]
        runtime_venv = _validated_runtime_venv(child_env)
        if runtime_venv is not None:
            candidate = site_packages(runtime_venv)
            # Restore only a dependency path the launcher actually supplied, not a newly
            # selected generation that this still-running interpreter has never loaded.
            if any(_same_path(Path(entry), candidate)
                   for entry in child_env.get("PYTHONPATH", "").split(os.pathsep) if entry):
                _runtime_path = str(candidate)
    _strip_hermes_owned_pythonpath(child_env)
    _existing_pp = child_env.get("PYTHONPATH", "")
    _pp_parts = [tmpdir]
    if _runtime_path is not None:
        _pp_parts.append(_runtime_path)
    _pp_parts.extend(_packed_sdks)
    if _uses_hermes_python_environment(child_python):
        from hermes_cli._startup_fast import project_root_str
        _pp_parts.append(project_root_str())
    elif child_python not in _external_env_logged:
        # Surface once per interpreter so "import hermes_constants fails" is diagnosable.
        _external_env_logged.add(child_python)
        logger.info("execute_code: child interpreter %s is outside the Hermes "
                    "environment; hermes root omitted from PYTHONPATH", child_python)
    if _existing_pp:
        _pp_parts.append(_existing_pp)
    child_env["PYTHONPATH"] = os.pathsep.join(_pp_parts)
    # The kernel runs the same managed toolchain the terminal does, so a command it runs must
    # resolve what the terminal resolves. The process PATH the scrub passed through lacks
    # ``$HERMES_HOME/bin`` (the managed ``uv``: install.sh writes it there and nothing puts it on
    # PATH) and ``~/.local/bin``, so on an install whose only uv is the managed one a kernel
    # script's ``subprocess.run(["uv", ...])`` dies with FileNotFoundError. Appended, not
    # prepended — the same completion the terminal subshell gets, so user entries keep
    # precedence. POSIX-only by construction: the helper is a Windows no-op passthrough.
    from terminal_backends.local import _append_missing_sane_path_entries  # health: allow PLC0415 -- the terminal stack is slow to import and only a spawn needs it

    child_env["PATH"] = _append_missing_sane_path_entries(child_env.get("PATH", ""))
    return child_env


# Interpreter-probe caches: success-only dicts (FIFO-evicted at the cap) rather than lru_cache —
# a transient probe failure (fork pressure, 5s timeout) must not stick for the process lifetime.
_PROBE_CACHE_MAX = 32
_usable_python_cache: dict = {}
_python_prefix_cache: dict = {}

# Interpreter paths already reported as outside the Hermes environment.
_external_env_logged: set = set()


def _cache_probe_result(cache: dict, key: str, value):
    """Insert into a bounded probe cache, FIFO-evicting at the cap."""
    if len(cache) >= _PROBE_CACHE_MAX:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _probe_python(python_path: str, code: str, *, text: bool = False):
    """Run ``python_path -c code``; None if missing, unspawnable, or past the 5s timeout. The
    project interpreter runs its own startup code (``sitecustomize``, ``.pth`` files) here, before
    the scrubbed kernel does, so it gets the kernel's own scrubbed environment and reports the
    interpreter as the kernel will run it."""
    probe_env = _scrub_child_env(_session_environ(), toolchain=_client_toolchain())
    try:
        return subprocess.run(
            [python_path, "-c", code], timeout=5, capture_output=True, text=text,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            stdin=subprocess.DEVNULL, env=probe_env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired, subprocess.SubprocessError):
        return None


def _is_usable_python(python_path: str) -> bool:
    """Whether the interpreter is Python 3.8+ (what the RPC stubs need); success cached, failure retried."""
    cached = _usable_python_cache.get(python_path)
    if cached is not None:
        return cached
    result = _probe_python(python_path, "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)")
    if result is None:
        return False
    usable = result.returncode == 0
    _cache_probe_result(_usable_python_cache, python_path, usable)
    return usable


def _python_environment_prefix(python_path: str) -> str:
    """Resolved ``sys.prefix`` reported by *python_path* ("" on failure; failures are not cached)."""
    cached = _python_prefix_cache.get(python_path)
    if cached is not None:
        return cached
    result = _probe_python(python_path, "import sys; print(sys.prefix)", text=True)
    if result is not None and result.returncode == 0 and result.stdout.strip():
        prefix = os.path.realpath(result.stdout.strip())
        _cache_probe_result(_python_prefix_cache, python_path, prefix)
        return prefix
    return ""


def _uses_hermes_python_environment(python_path: str) -> bool:
    """Whether *python_path* belongs to Hermes's active Python environment. Short-circuits when
    it IS the running interpreter (by path or realpath — covers ``uv run`` venvs) so no probe
    runs on the default strict path and a flaky probe can never drop the hermes root."""
    if python_path == sys.executable or os.path.realpath(python_path) == os.path.realpath(sys.executable):
        return True
    return _python_environment_prefix(python_path) == os.path.realpath(sys.prefix)


def _resolve_child_python(mode: str, child_cwd: str = "") -> str:
    """Child interpreter: ``sys.executable`` in strict mode; in project mode the active
    VIRTUAL_ENV/CONDA_PREFIX python if it exists and passes the 3.8+ probe, else ``sys.executable``."""
    if mode != "project":
        return sys.executable
    environ = _session_environ()  # a local session's: its client's venv/conda, not the daemon's
    subdir, exe_names = ("Scripts", ("python.exe", "python3.exe")) if _IS_WINDOWS else ("bin", ("python", "python3"))
    for var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        root = environ.get(var, "").strip()
        if root and child_cwd and not os.path.isabs(root):
            # Probe the same environment the child will launch, not the daemon's cwd.
            root = os.path.join(os.path.realpath(child_cwd), root)
        for exe in exe_names if root else ():
            candidate = os.path.join(root, subdir, exe)
            if not (os.path.isfile(candidate) and os.access(candidate, os.X_OK)):
                continue
            if _is_usable_python(candidate):
                return candidate
            logger.info("execute_code: skipping %s=%s (Python version < 3.8 or broken). "
                        "Using sys.executable instead.", var, candidate)
            return sys.executable
    return sys.executable


# What the fallback notice calls the launch directory when nothing names it (getcwd() cannot).
_LAUNCH_DIR_LABEL = "of the Hermes process (the directory it was started in)"


def _child_cwd_ladder(mode: str, staging_dir: str, task_id: str = "") -> tuple[str, str]:
    """``(child cwd, wanted-but-gone directory)``. Strict: the staging dir. Project mirrors the
    terminal/file-tool ladder so every file-writing path agrees: session cwd record (`cd` state) →
    registered ``session.cwd.set`` override → TERMINAL_CWD → process cwd → staging dir (never
    Popen on a missing cwd).

    The second item is ``""`` when the script runs where the session expects. Otherwise it is
    the first rung that names a directory which no longer exists (the session's record, its
    override, TERMINAL_CWD), or the launch directory when only that is gone, so the result can
    tell the model its relative paths resolved somewhere else.

    (#56047)
    """
    if mode != "project":
        return staging_dir, ""
    missing = ""  # the first rung that names a directory which is gone
    if task_id:
        recorded = tool_session_cwd(task_id)
        if recorded and os.path.isdir(recorded):
            return recorded, ""
        missing = str(recorded or "")
        session_cwd = _registered_task_cwd_override(task_id)
        if session_cwd and os.path.isdir(session_cwd):
            return session_cwd, missing
        missing = missing or str(session_cwd or "")
    raw = scope_terminal_cwd().strip()
    # "auto", "cwd" and "." mean "not configured": no directory to look for, or to report as gone.
    configured = "" if raw.lower() in _TERMINAL_CWD_SENTINELS else os.path.expanduser(raw)
    if configured and os.path.isdir(configured):
        return configured, missing
    missing = missing or configured
    # process_cwd(): a deleted process cwd (removed worktree) is skipped, not raised.
    launch = process_cwd()
    if launch and os.path.isdir(launch):
        return launch, missing
    return staging_dir, missing or _LAUNCH_DIR_LABEL


def _resolve_child_cwd(mode: str, staging_dir: str, task_id: str = "") -> str:
    """The directory half of :func:`_child_cwd_ladder`."""
    return _child_cwd_ladder(mode, staging_dir, task_id)[0]
