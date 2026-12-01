"""Profile-scoped credential resolution for multi-profile gateway multiplexing.

The multiplexing gateway serves many profiles from one process; each profile's
``.env`` keys **cannot** be unioned into ``os.environ`` (profile A's keys would
leak into profile B's turns and subprocesses). This module is a fail-closed,
context-local secret scope: ``set_secret_scope(mapping)`` installs the active
profile's secrets for the current task (a contextvar, so it propagates into the
agent's worker thread via ``copy_context()``); ``get_secret(name)`` reads from
it and, when multiplexing is active with no scope set, RAISES rather than
falling back to ``os.environ``. Design: ``website/docs/developer-guide/multiplexing-gateway.md``.
"""
from __future__ import annotations

import codecs
import os
import re
import threading
from collections import OrderedDict
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Tuple


# Process-global (describes the deployment mode, not a per-task value): set once
# at gateway startup when gateway.multiplex_profiles is true.
_MULTIPLEX_ACTIVE: bool = False
# Launch home pinned by set_multiplex_active(True) itself (None: no auto-pin outstanding).
_AUTO_PINNED_HOME = None

# Context-local counterpart: a task serving a profile OTHER than the process's own, inside a
# process that is not a multiplexer as a whole — the desktop backend's cron ticker firing a
# sibling profile's job. Every isolation keyed on ``is_multiplex_active()`` (the routed-dotenv
# guard, ``get_secret``'s fail-closed miss, subprocess scrubbing, passthrough) applies inside
# it while the process's own turns keep single-profile semantics. A contextvar, so it reaches
# the pool worker together with the home override via ``copy_context()``.
_MULTIPLEX_CONTEXT: ContextVar[bool] = ContextVar("_MULTIPLEX_CONTEXT", default=False)


def set_multiplex_active(active: bool) -> None:
    """Mark whether the process is a profile multiplexer (get_secret fails closed).

    Activation also pins the launch home for routed-profile decisions
    (``hermes_constants.pin_process_hermes_home``) unless an embedding host already pinned one:
    from here on "is this task routed" compares the override against the home the process was
    launched with, not against whatever a host later mirrors into ``os.environ["HERMES_HOME"]``.
    Deactivation releases only the pin activation itself created — a transient toggle
    (``gateway_migrate._multiplex_read_mode``, a cron worker restoring the caller's mode) must not
    drop the host's explicit pin (#119242)."""
    global _MULTIPLEX_ACTIVE, _AUTO_PINNED_HOME
    from hermes_constants import (
        get_routing_process_hermes_home,
        pin_process_hermes_home,
        process_hermes_home_is_pinned,
    )
    _MULTIPLEX_ACTIVE = bool(active)
    if _MULTIPLEX_ACTIVE:
        if not process_hermes_home_is_pinned():
            _AUTO_PINNED_HOME = get_routing_process_hermes_home()
            pin_process_hermes_home(_AUTO_PINNED_HOME)
    elif _AUTO_PINNED_HOME is not None:
        if get_routing_process_hermes_home() == _AUTO_PINNED_HOME:
            pin_process_hermes_home(None)
        _AUTO_PINNED_HOME = None


def set_multiplex_context(active: bool) -> Token:
    """Run the current task under multiplex semantics regardless of the process flag.
    Returns a reset token; pair with :func:`reset_multiplex_context` in a ``finally``."""
    return _MULTIPLEX_CONTEXT.set(bool(active))


def reset_multiplex_context(token: Token) -> None:
    _MULTIPLEX_CONTEXT.reset(token)


def is_multiplex_active() -> bool:
    """True in a multiplexing process, or for a task running under multiplex semantics."""
    return _MULTIPLEX_ACTIVE or _MULTIPLEX_CONTEXT.get()


def serves_routed_profile() -> bool:
    """True when the current task runs for a profile other than the process's own: always under
    multiplexing, else when a HERMES_HOME override names another home (dashboard/desktop backend,
    per-profile cron ticker) or a secret scope stamped with a foreign home is bound. The MCP
    registry scope and the check_fn cache key both follow this predicate so a served profile's
    view never aliases the launch profile's (#111151). A host that mirrors the turn's profile into
    ``HERMES_HOME`` pins its own home with ``hermes_constants.pin_process_hermes_home`` so the
    mirror cannot flip this predicate."""
    if is_multiplex_active():
        return True
    from hermes_constants import get_hermes_home_override, get_routing_process_hermes_home, hermes_home_key
    own = hermes_home_key(get_routing_process_hermes_home())
    bound = _bound_secrets()
    if bound is not None and bound.profile_home and hermes_home_key(bound.profile_home) != own:
        return True
    override = get_hermes_home_override()
    return override is not None and hermes_home_key(override) != own


def _bound_secrets():
    """The installed secret scope: the ``secrets`` field of the runtime scope state."""
    from hermes_scope import current_state
    return current_state().secrets


# A launch-profile body that entered before this process started multiplexing (no scope bound,
# single-profile semantics): the launch profile's own mapping to read once fail-closed is armed
# mid-body. Set only by ``tui_gateway.launch_profile_policy.launch_body``; never ``os.environ``.
_LAUNCH_BODY_SCOPE: ContextVar[Optional[Callable[[], Mapping[str, str]]]] = ContextVar(
    "_LAUNCH_BODY_SCOPE", default=None)


def set_launch_body_scope(resolver: Callable[[], Mapping[str, str]]) -> Token:
    return _LAUNCH_BODY_SCOPE.set(resolver)


def reset_launch_body_scope(token: Token) -> None:
    _LAUNCH_BODY_SCOPE.reset(token)


class UnscopedSecretError(RuntimeError):
    """A secret was read in multiplex mode with no scope installed.

    The fix is to wrap the call path in ``set_secret_scope(...)`` (the per-turn
    / per-adapter profile scope), not to widen the global allowlist.

    ``str(exc)`` is the ONE sentence an end user can act on; the developer diagnosis
    (which secret, which doc) rides ``__notes__`` so tracebacks and logs keep it.
    """

    def __init__(self, secret_name: str = "", developer_detail: str = ""):
        # Older callers passed the whole developer sentence positionally
        # (``UnscopedSecretError("get_secret('X') called with no scope ...")``); a secret
        # name never contains whitespace, so treat such a string as the detail.
        if secret_name and not developer_detail and any(ch.isspace() for ch in secret_name):
            secret_name, developer_detail = "", secret_name
        what = f"this profile's {secret_name}" if secret_name else "this profile's API key"
        super().__init__(
            f"Hermes could not read {what} (an internal profile-scoping bug on the multiplexed "
            "gateway, not your configuration). Run `hermes gateway restart`; if it keeps happening, "
            "report it with `hermes debug share`."
        )
        self.secret_name = secret_name
        self.developer_detail = developer_detail
        if developer_detail:
            self.add_note(developer_detail)


def set_secret_scope(secrets: Optional[Mapping[str, str]], *, profile_home: Optional[str] = None):
    """Install the active profile's secret mapping; ``None`` clears. Returns a token for
    :func:`reset_secret_scope`.

    ``profile_home`` stamps the home the mapping was built for so
    ``serves_routed_profile`` detects a foreign-home scope even when the binder
    deliberately skips the HERMES_HOME override.

    Legacy setter: new code binds a scope (``agent.runtime_scope.bind_profile_scope``). With a
    scope bound, a mapping for another profile (``profile_home``; unstamped means the process
    home) moves the whole scope to that profile with *secrets* as its secret scope (local) or
    raises ``ScopeSwitchRefused`` (hosted); clearing raises ``ScopeSwitchRefused`` too, since the
    scope's home and terminal policy would stay behind."""
    from hermes_scope import BoundSecrets, ScopeSwitchRefused, current_scope, push_state
    scope = current_scope()
    if scope is not None:
        if secrets is None:
            raise ScopeSwitchRefused(
                "set_secret_scope(None) inside a bound scope would leave its home and terminal "
                "policy without their secrets; bind a scope at the activity's entry point")
        from agent.runtime_scope import legacy_switch
        from hermes_constants import get_routing_process_hermes_home
        # Unstamped marks the launch profile, by the same identity serves_routed_profile uses.
        switched = legacy_switch(profile_home or get_routing_process_hermes_home(), secrets=secrets)
        if switched is not None:
            return switched
    bound = None if secrets is None else BoundSecrets(secrets, str(profile_home) if profile_home else None)
    return push_state(secrets=bound)


def reset_secret_scope(token) -> None:
    token.reset()


def current_secret_scope() -> Optional[Mapping[str, str]]:
    """The active secret mapping, or None when no scope is installed."""
    bound = _bound_secrets()
    return bound.mapping if bound is not None else None


def current_secret_scope_home() -> Optional[str]:
    """The home the active scope was stamped with, or None when unstamped/unbound."""
    bound = _bound_secrets()
    return bound.profile_home if bound is not None else None


# Genuinely-global env vars: process/deployment settings, NOT profile secrets.
# They keep reading os.environ even in multiplex mode (routing them through the
# fail-closed path would wrongly crash). Keep this tight — when in doubt a
# value is a profile secret. Membership is exact name OR prefix.
_GLOBAL_ENV_EXACT = frozenset({
    # Hermes runtime / deployment
    "HERMES_HOME", "HERMES_PROFILE", "HERMES_GATEWAY_LOCK_DIR",
    "HERMES_MAX_ITERATIONS", "HERMES_API_TIMEOUT",
    "HERMES_REDACT_SECRETS", "HERMES_NOUS_TIMEOUT_SECONDS",
    "_HERMES_GATEWAY",
    # Managed-scope bootstrap: launch-only (see hermes_constants.LAUNCH_ONLY_ENV_KEYS) —
    # every process must resolve the SAME directory or a routed child silently loses
    # administrator policy, so it is never residue and never profile-scoped (#135200).
    "HERMES_MANAGED_DIR",
    # OS / interpreter
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "TZ", "PWD", "SHELL", "TMPDIR",
    "VIRTUAL_ENV", "PYTHONPATH", "SSL_CERT_FILE",
    # Kanban paths (per-board, not per-profile-secret)
    "HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_BOARD",
    # API-server LISTENER settings — deployment config (compose/systemd env),
    # which the scoped runner reload must keep seeing or containers silently
    # lose the api_server platform. API_SERVER_KEY is a credential: NOT here.
    # See #64674, #69379.
    "API_SERVER_ENABLED", "API_SERVER_HOST", "API_SERVER_PORT",
    "API_SERVER_CORS_ORIGINS",
    # Relay-connector ROUTING stamps injected by managed deploys. Every reader
    # (gateway.config, relay_url()/registration/self-provision) must resolve
    # the SAME value or the adapter registers while the platform is absent
    # from config. GATEWAY_RELAY_SECRET/_ID/_DELIVERY_KEY and IDP_* are auth
    # material and deliberately stay profile-scoped.
    "GATEWAY_RELAY_URL", "GATEWAY_RELAY_ENDPOINT",
    "GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS",
    "GATEWAY_RELAY_PLATFORMS", "GATEWAY_RELAY_BOT_IDS",
    "GATEWAY_RELAY_ROUTE_KEYS", "GATEWAY_RELAY_INSTANCE_ID",
    "GATEWAY_RELAY_WAKE_URL", "GATEWAY_RELAY_DISPLAY_NAME",
})
_GLOBAL_ENV_PREFIXES = (
    "HERMES_KANBAN_",
    "HERMES_TELEGRAM_",   # tuning knobs (batch delays, fallback toggles) — NOT the token
    "TERMINAL_",          # terminal/sandbox backend settings
)


def _is_global_env(name: str) -> bool:
    """True for genuinely process-global (non-profile-secret) env vars."""
    from hermes_constants import is_launch_only_env_key  # case-folded: Windows env names (#135200)
    return name in _GLOBAL_ENV_EXACT or name.startswith(_GLOBAL_ENV_PREFIXES) or is_launch_only_env_key(name)


def _environ_or(name: str, default: Optional[str]) -> Optional[str]:
    val = os.environ.get(name)
    return val if val is not None else default


def _store_published(name: str, bound) -> bool:
    """Whether ``os.environ``'s *name* is the selected store's mirror for the bound profile (the value its
    current publication there holds): never a launch-env credential to fall back on, so a revoked key stays
    revoked until the reload that drops the mirror. After that reload any value under the name is
    another layer's (a project ``.env``'s, the launch env's) and falls through."""
    from hermes_secret_port.routing import published_env_value, routed_provider
    live = os.environ.get(name)
    if live is None or routed_provider() is None:
        return False
    from hermes_constants import get_hermes_home
    return live == published_env_value(bound.profile_home or get_hermes_home(), name)


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """Resolve a credential by env-var name, honoring the active profile scope.

    Global vars always read ``os.environ``. With a scope installed, a miss returns
    ``default`` under multiplexing (never another profile's ``os.environ`` value)
    but falls through to ``os.environ`` otherwise — single-profile deployments
    inject credentials via the process env (systemd, ``op run``), so the scope
    must stay a ``.env`` overlay, not a blindfold (otherwise cron 401s). With no
    scope: multiplex INACTIVE reads ``os.environ``; ACTIVE raises (fail closed).
    """
    if _is_global_env(name):
        return _environ_or(name, default)
    bound = _bound_secrets()
    if bound is not None:
        val = bound.mapping.get(name)
        if val is not None:
            return val
        return default if serves_routed_profile() or _store_published(name, bound) else _environ_or(name, default)
    if is_multiplex_active():
        launch_scope = _LAUNCH_BODY_SCOPE.get()
        if launch_scope is not None:
            return launch_scope().get(name, default)
        raise UnscopedSecretError(
            name,
            f"get_secret({name!r}) called with no profile secret scope active "
            f"while multiplexing is on. This credential read must run inside a "
            f"set_secret_scope(...) block (the per-turn / per-adapter profile "
            f"scope). Reading os.environ here would risk leaking another "
            f"profile's value. See website/docs/developer-guide/multiplexing-gateway.md "
            f"(Workstream A).",
        )
    return _environ_or(name, default)


def secret_source_label(name: str) -> str:
    """``" (from Bitwarden)"``-style suffix naming the external secret source (a secret-source plugin)
    that supplied env var *name*; ``""`` for ``.env`` / shell values. Public for plugins' status lines."""
    from hermes_cli.env_loader import format_secret_source_suffix

    return format_secret_source_suffix(name)


def get_secret_str(name: str, default: str = "") -> str:
    """``get_secret`` for callers that want a ``str``: ``default`` only when the secret is genuinely
    unset. Still raises ``UnscopedSecretError`` — swallowing it hides a spawn-site bug."""
    val = get_secret(name, default)
    return default if val is None else val


def _strip_inline_comment(value: str) -> str:
    """Strip a dotenv-style inline comment (python-dotenv semantics): quoted values
    scan to the matching close quote (backslash-aware for double quotes) and drop a
    trailing ``# ...``, else stay untouched; unquoted values truncate only at a
    ``#`` PRECEDED BY WHITESPACE (``foo#bar`` survives, ``value # c`` → ``value``)."""
    value = value.strip()
    if not value:
        return value
    quote = value[0]
    if quote in ("'", '"'):
        i = 1
        while i < len(value):
            ch = value[i]
            if quote == '"' and ch == "\\":
                i += 2  # skip the escaped character
                continue
            if ch == quote:
                return value[: i + 1] if value[i + 1:].lstrip().startswith("#") else value
            i += 1
        return value  # unterminated quote: leave as-is
    return re.split(r"\s+#", value, maxsplit=1)[0].strip()


def _parse_env_value(raw_value: str) -> str:
    """Parse the small .env value subset Hermes writes itself (bare, 'single', or "double" with
    ``\\"`` / ``\\\\`` escapes)."""
    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        quoted = value[1:-1]
        parsed: list[str] = []
        i = 0
        while i < len(quoted):
            escaped = quoted[i] == "\\" and quoted[i + 1:i + 2] in ('"', "\\")
            parsed.append(quoted[i + 1] if escaped else quoted[i])
            i += 2 if escaped else 1
        return "".join(parsed)
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1]
    return value


# Per-path memo of parsed ``.env`` files. ``build_profile_secret_scope()`` runs on every gateway
# turn, cron fire, MCP/browser adoption and housekeeping drain, and each call used to re-read and
# re-parse the whole file.
#
# FRESHNESS: every call still OPENS and READS the file (a few hundred bytes) and keys on its exact
# bytes; only the decode + parse is skipped. A stat identity is not enough: a kernel that stamps
# mtime/ctime from the coarse (jiffy) clock leaves (mtime, size, inode, ctime) unchanged across an
# in-place same-size rewrite inside one tick, and ``/reload`` then served the old value (CI run
# 39146191939). The open keeps close-to-open revalidation on NFS, and a vanished/unreadable file
# fails the open and is never cached (a transient EACCES must not become "this profile has no
# secrets"). ``invalidate_env_file_cache()`` is the explicit knob; ``hermes_cli.config.
# invalidate_env_cache()`` calls it for Hermes's own .env writers.
_ENV_FILE_CACHE: OrderedDict[str, tuple[bytes, dict[str, str]]] = OrderedDict()
_ENV_FILE_CACHE_LOCK = threading.Lock()
_ENV_FILE_CACHE_MAX = 64  # one entry per profile home in practice


def invalidate_env_file_cache(env_path: Optional[Path] = None) -> None:
    """Drop one path from the ``load_env_file()`` memo, or all of them."""
    with _ENV_FILE_CACHE_LOCK:
        if env_path is None:
            _ENV_FILE_CACHE.clear()
        else:
            _ENV_FILE_CACHE.pop(str(env_path), None)


def _decode_env_bytes(raw: bytes) -> str:
    """BOM stripped; invalid UTF-8 falls back to latin-1 exactly as
    ``env_loader._load_dotenv_with_fallback`` installs it into ``os.environ``."""
    raw = raw.removeprefix(codecs.BOM_UTF8)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _parse_env_text(text: str) -> dict[str, str]:
    """Tokenize already-read ``.env`` text. See :func:`load_env_file`."""
    secrets: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key:
            secrets[key] = _parse_env_value(_strip_inline_comment(value))
    return secrets


def load_env_file(env_path: Path, *, for_overwrite_check: bool = False) -> dict[str, str]:
    """THE ``.env`` tokenizer: every reader (profile scope, ``hermes_cli.config.load_env``, the dashboard
    scrub, skill secret capture, managed .env, setup prompts) parses through here so no two boundaries
    disagree on which keys/values a file defines. Dict only — never touches ``os.environ``. ``export``
    prefix, ``#`` comments, quote escapes reversed; a BOM is stripped so it doesn't prefix the first key.
    Invalid UTF-8 decodes as latin-1, exactly like ``env_loader._load_dotenv_with_fallback`` installs it
    into ``os.environ``. Absent/unreadable → ``{}``.

    A file in the home of a profile a plugin runs elsewhere (``hermes_cli.profiles_run_elsewhere``) also
    reads as ``{}`` and is not opened: that backend writes the file, so no reader on this host takes a
    value from it. Hermes's own ``.env`` writers do not read through here and still write it.
    *for_overwrite_check* is for a writer that asks what a file holds before it replaces the file: it
    reads a marked home's file too, because "not read here" must not pass for "holds nothing".

    Memoised per path on the file's exact bytes (see the cache comment above). Always
    returns a fresh dict: callers mutate what they get back (``build_profile_secret_scope`` layers
    external secrets over it).
    """
    key = str(env_path)
    from hermes_cli.profiles_run_elsewhere import home_runs_elsewhere
    if not for_overwrite_check and home_runs_elsewhere(Path(env_path).parent):
        return {}
    try:
        with open(env_path, "rb") as handle:
            raw = handle.read()
    except OSError:
        # Gone or unreadable: drop any entry so a stale map cannot outlive the file.
        invalidate_env_file_cache(env_path)
        return {}

    with _ENV_FILE_CACHE_LOCK:
        cached = _ENV_FILE_CACHE.get(key)
        if cached is not None and cached[0] == raw:
            _ENV_FILE_CACHE.move_to_end(key)
            return dict(cached[1])
    secrets = _parse_env_text(_decode_env_bytes(raw))
    with _ENV_FILE_CACHE_LOCK:
        _ENV_FILE_CACHE[key] = (raw, dict(secrets))
        _ENV_FILE_CACHE.move_to_end(key)
        while len(_ENV_FILE_CACHE) > _ENV_FILE_CACHE_MAX:
            _ENV_FILE_CACHE.popitem(last=False)
    return secrets


def build_profile_secret_scope(hermes_home: Path, *, process_home: Optional[bool] = None,
                               template_env: Optional[dict[str, str]] = None) -> Mapping[str, str]:
    """Build a profile's secret mapping from ``<home>/.env`` plus its external
    secret sources. Global vars are NOT copied in — ``get_secret`` reads those
    from ``os.environ`` — so the scope holds only profile secrets.

    *process_home* says whether *hermes_home* is this process's own profile, for a caller that decided
    it by another rule (the plugin host's launcher, by the key remembered for the process's own path);
    by default it is ``_is_process_home``, where that path leads now. *template_env* is what the process's
    own profile's ``.env`` templates resolve against in place of the live process env, its dotenv output
    already peeled back (``env_loader.dotenv_lookup_from``); a process-global key keeps the live env's value,
    as ``get_secret`` reads that key from ``os.environ``, and a line naming one sees that value."""
    from hermes_secret_port.routing import routed_provider_for
    provider = routed_provider_for(Path(hermes_home))
    if provider is not None:
        return LiveSecretScope.for_profile(hermes_home, provider, lambda home: _build_profile_secret_scope(
            home, process_home=process_home, template_env=template_env))
    return _build_profile_secret_scope(hermes_home, process_home=process_home, template_env=template_env)


def _build_profile_secret_scope(hermes_home: Path, *, process_home: Optional[bool] = None,
                                template_env: Optional[dict[str, str]] = None) -> dict[str, str]:
    """The file-backed builder; stores replace only its raw profile read."""
    from hermes_secret_port.routing import read_profile_env
    secrets = read_profile_env(Path(hermes_home) / ".env")
    # Launch-only keys are never profile secrets (#135200): get_secret consults
    # _is_global_env first, but direct scope.get readers (e.g. platform_gate_env
    # under multiplexing) do not — a planted .env entry would otherwise survive
    # into the mapping as a readable value. The external/managed paths below
    # already drop them via _is_global_env; this is the one entry that doesn't.
    from hermes_constants import is_launch_only_env_key
    secrets = {k: v for k, v in secrets.items() if not is_launch_only_env_key(k)}
    dotenv = dict(secrets)
    try:
        from hermes_cli.env_loader import get_secret_source_values
        external_secrets = get_secret_source_values(Path(hermes_home))
    except Exception:  # health: allow BLE001 -- external sources are optional, preserving the local builder
        external_secrets = {}
    secrets.update((k, v) for k, v in external_secrets.items() if not _is_global_env(k))
    # The DEFAULT profile's config.yaml allow_all_users grant lives only in os.environ (bridged by
    # gateway.config_loader); scoped gate readers under multiplex never fall to os.environ, so seed it
    # into that profile's own mapping. A secondary never inherits it (#80099 class).
    from gateway.config_loader import bridged_allow_all_users
    bridged = bridged_allow_all_users()
    if bridged is not None and _owns(hermes_home, process_home):
        secrets.setdefault("GATEWAY_ALLOW_ALL_USERS", bridged)
    # Administrator-managed ``.env`` LAST, with override: the launch process applies it that way
    # (``env_loader._apply_managed_env``) so policy beats a user's own value. Under multiplex
    # semantics ``get_secret`` never reads ``os.environ`` on a scope miss, so a scope built from
    # the profile files alone would drop a managed-only credential and let the user's value win a
    # managed-vs-user collision (#111187 review). Every multiplex-authoritative scope — gateway
    # turn, routed cron fire, external worker — is built here, so managed authority is composed
    # once, not restored by each consumer.
    from hermes_cli.managed_scope import load_managed_env  # fail-open: {} when no managed scope

    managed = {k: v for k, v in load_managed_env().items() if not _is_global_env(k)}
    secrets.update(managed)
    _expand_dotenv_templates(secrets, hermes_home, {**dotenv, **managed}, process_home=process_home,
                             template_env=template_env)
    return secrets


def _owns(hermes_home: Path, process_home: Optional[bool]) -> bool:
    """*process_home* when a caller decided it, else whether *hermes_home* is where the process's own path leads
    now. Asked only where an answer is needed: it resolves both paths."""
    return _is_process_home(hermes_home) if process_home is None else process_home


def _expand_dotenv_templates(secrets: dict[str, str], hermes_home: Path, raw: dict[str, str], *,
                             process_home: Optional[bool], template_env: Optional[dict[str, str]]) -> None:
    """Resolve ``${VAR}`` / ``${VAR:-default}`` in values that came from the dotenv layers, with
    ``load_hermes_dotenv``'s own resolver, so the scope and ``os.environ`` agree on what a file says:
    ``TELEGRAM_HOME_CHANNEL=${TELEGRAM_USER_ID}`` otherwise reached cron delivery as the literal
    template (#137080). A value another source replaced (an external secret) is left alone.

    Another profile's references resolve against process-global vars only: the launch process's
    shell exports and external secrets are the launch profile's, and ``${OPENAI_API_KEY:-default}``
    in a satellite must take its default, never the gateway's key."""
    templated = {k: v for k, v in raw.items() if "${" in v and secrets.get(k) == v}
    if not templated:
        return
    from hermes_cli.env_loader import resolve_home_dotenv
    owned = _owns(hermes_home, process_home)
    if owned:
        lookup = template_env  # None: the live env, peeled as it is read
    else:
        lookup = {k: v for k, v in os.environ.items() if _is_global_env(k)}
    # A process-global key is read from os.environ, where the dotenv load expanded it against the live env: with
    # a template env it keeps that expansion, and a later line naming it sees it (a value config.yaml bridged over
    # it still differs, as on main).
    pinned = _is_global_env if owned and template_env is not None else None
    resolved = resolve_home_dotenv(Path(hermes_home), lookup_env=lookup, live_names=pinned)
    secrets.update((k, resolved[k]) for k in templated if k in resolved)


def _is_process_home(hermes_home: Path) -> bool:
    """Is *hermes_home* the profile this process serves as its own? Same launch-home identity as
    ``serves_routed_profile()``: a host that mirrors a served profile into ``HERMES_HOME`` would
    otherwise seed the launch profile's bridged allow-all grant into that profile's scope.
    Both sides compare through ``hermes_home_key`` (the resolved-key cache the registry overlays
    and MCP trust already key on), not a raw ``Path.resolve()`` per call: this runs on the gateway
    event loop for every admitted turn, and Windows watchdog dumps caught that resolve stalling it
    (#145022). A moved home goes through ``reset_hermes_home_key_cache()``."""
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key
    try:
        return hermes_home_key(hermes_home) == hermes_home_key(get_routing_process_hermes_home())
    except OSError:
        return False


class LiveSecretScope(Mapping[str, str]):
    """Read-through composition: the store is never copied into an installed scope."""

    def __init__(self, layers, *, profile_home=None):
        self.profile_home = profile_home
        self.layers = ({}, *layers)  # writable caller overlay, then highest precedence first

    @classmethod
    def for_profile(cls, home, provider, builder):
        scope = cls((), profile_home=Path(home))
        scope.provider = provider
        scope.builder = builder
        scope._cell = (None, {})
        scope._unserved = None  # the builder's file composition once a plugin marks the home: see refresh
        scope._builds = set()
        scope._condition = threading.Condition()
        scope.refresh()
        return scope

    @property
    def version(self):
        return self._cell[0]

    def _install_snapshot(self, snapshot):
        from hermes_secret_port.routing import bootstrap_generation
        version = (snapshot.version, bootstrap_generation(self.profile_home))
        with self._condition:
            while version in self._builds:
                self._condition.wait()
            if self.version is not None and version <= self.version:
                return
            self._builds.add(version)
        try:
            values = self.builder(self.profile_home)
            with self._condition:
                if self.version is None or version > self.version:
                    self._cell = (version, values)
        finally:
            with self._condition:
                self._builds.remove(version)
                self._condition.notify_all()

    def refresh(self):
        from hermes_secret_port.routing import bootstrap_generation, live_bootstrap_env, publish, store_serves_home
        if not store_serves_home(self.profile_home):
            # Marked to run elsewhere since it was built: compose it as a fresh build of the home does
            # (sources and managed values), never asking the store about a home it does not serve.
            self._unserved = self.builder(self.profile_home)
            return
        if self._unserved is not None:
            # Served again: the backend that ran the home meanwhile may have rewritten its local bootstrap
            # credentials with the store unchanged. A new bootstrap generation rebuilds the composed cell
            # and keeps its version comparable for a concurrent reader.
            live_bootstrap_env(self.profile_home, self.provider)  # before a reader can see the cell served
            self._unserved = None
        while True:
            snapshot = self.provider.current_snapshot(self.profile_home)
            publish(snapshot, home=self.profile_home, consumer=self._install_snapshot)
            current = self.provider.current_snapshot(self.profile_home)
            if self.version >= (current.version, bootstrap_generation(self.profile_home)):
                return

    def _maps(self):
        if self.profile_home is not None:
            from hermes_secret_port.routing import store_serves_home
            unserved = self._unserved
            if unserved is None or store_serves_home(self.profile_home):
                self.refresh()
                unserved = self._unserved
            return iter((self.layers[0], self._cell[1] if unserved is None else unserved))
        return (layer() if callable(layer) else layer for layer in self.layers)

    def __getitem__(self, name):
        for layer in self._maps():
            try:
                return layer[name]
            except KeyError:
                continue
        raise KeyError(name)

    def __setitem__(self, name, value):
        self.layers[0][name] = value

    def update(self, values):
        self.layers[0].update(values)

    def setdefault(self, name, value):
        if name not in self:
            self[name] = value
        return self[name]

    def __iter__(self):
        return iter(dict.fromkeys(name for layer in self._maps() for name in layer))

    def __len__(self):
        return len(set(iter(self)))

    def copy(self):
        """Materialise once at a child-process or serialization boundary."""
        result = {}
        for layer in reversed(tuple(self._maps())):
            result.update(layer.copy() if isinstance(layer, LiveSecretScope) else layer)  # one snapshot per layer
        return result

    def items(self):
        """One snapshot: Mapping's view enumerates, then looks each name up in a later version."""
        return self.copy().items()

    def values(self):
        return self.copy().values()


def overlay_secret_scope(base, overlay):
    """Compose caller-owned values structurally; local stores retain their exact dict behavior."""
    if isinstance(base, LiveSecretScope):
        return LiveSecretScope((dict(overlay), base))
    return {**base, **overlay}


def refresh_installed_secret_scope(hermes_home: Path) -> bool:
    """Fold a fresh build of *hermes_home*'s secrets into the INSTALLED scope, in place.

    A scope is frozen when installed, but a fire can learn of new values afterwards: a routed cron
    fire's first agent build discovers plugin secret sources, and under multiplex semantics the
    reload that follows is hydrate-only (never ``os.environ``), so nothing else would carry those
    values into the scope this fire already holds. True when a scope was updated; False when none
    is installed, or when the installed scope belongs to another home than *hermes_home* (its stamp;
    unstamped means the process home): another home's secrets never replace it."""
    bound = _bound_secrets()
    scope = bound.mapping if bound is not None else None
    if isinstance(scope, LiveSecretScope):
        from hermes_constants import hermes_home_key
        # Source discovery may change the non-store layers. Preserve the caller overlay,
        # replacing only the profile composition, never the dereferenced store values.
        def refresh(layer):
            if not isinstance(layer, LiveSecretScope):
                return
            if layer.profile_home is not None and hermes_home_key(layer.profile_home) == hermes_home_key(hermes_home):
                from hermes_secret_port.routing import live_bootstrap_env
                live_bootstrap_env(hermes_home, layer.provider)
                layer.refresh()
            else:
                for child in layer.layers:
                    refresh(child)
        refresh(scope)
        return True
    if not isinstance(scope, dict):
        return False
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key
    owner = bound.profile_home or get_routing_process_hermes_home()
    if hermes_home_key(owner) != hermes_home_key(hermes_home):
        return False
    # REPLACE, don't merge: the rebuild is the profile's current truth, so a name a source has
    # stopped supplying (rotated, revoked, source removed) must disappear from the fire's scope
    # rather than survive as the stale value dict.update() would keep. Rebuilt through
    # ``owner_secret_scope``: the process home's scope also carries the env frozen at activation
    # (systemd / ``op run`` / docker ``-e`` keys, YAML-bridged allowlists) that no file can rebuild.
    from tui_gateway.launch_profile_policy import owner_secret_scope
    rebuilt = owner_secret_scope(hermes_home)
    # Update first, then drop what is gone: a concurrent reader never sees an emptied scope.
    scope.update(rebuilt)
    for name in [n for n in scope if n not in rebuilt]:
        scope.pop(name, None)
    return True
