"""MCP domain models, typed ``MCPRuntimeStore``, scope helpers, and engine constants."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import json
import logging
import math
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Optional

from utils.booleans import parse_bool_token

if TYPE_CHECKING:
    from tools.mcp.connection import MCPServerTask
    from tools.mcp.policy import CostPolicy

logger = logging.getLogger("tools.mcp.client")


@dataclass
class MCPRuntimeStore:
    """Single typed runtime state container owned by ``MCPManager`` (replaces 20 module globals)."""

    servers: dict[ServerKey, MCPServerTask] = field(default_factory=dict)
    scope_keys: dict[ServerKey, Optional[str]] = field(default_factory=dict)
    tool_scopes: dict[ServerKey, set[Optional[str]]] = field(default_factory=dict)
    adopted_identities: dict[ServerKey, dict[Optional[str], Optional[str]]] = field(default_factory=dict)
    connecting: set[ServerKey] = field(default_factory=set)
    connect_errors: dict[ServerKey, str] = field(default_factory=dict)
    orphaned_adopters: dict[str, set[str]] = field(default_factory=dict)
    lazy_configs: dict[ServerKey, dict[str, Any]] = field(default_factory=dict)
    lazy_fingerprints: dict[ServerKey, str] = field(default_factory=dict)
    lazy_tool_names: dict[ServerKey, list[str]] = field(default_factory=dict)
    connect_retry_after: dict[ServerKey, float] = field(default_factory=dict)
    connect_failures: dict[ServerKey, int] = field(default_factory=dict)
    error_counts: dict[ServerKey, int] = field(default_factory=dict)
    breaker_opened_at: dict[ServerKey, float] = field(default_factory=dict)
    errors_all_application: dict[ServerKey, bool] = field(default_factory=dict)
    trust_levels: dict[ServerKey, str] = field(default_factory=dict)
    tool_read_only_hints: dict[ServerKey, dict[str, bool]] = field(default_factory=dict)
    cost_policies: dict[ServerKey, CostPolicy] = field(default_factory=dict)
    parallel_safe: set[ServerKey] = field(default_factory=set)
    tool_server_names: dict[str, str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    loop: Optional[asyncio.AbstractEventLoop] = None
    thread: Optional[threading.Thread] = None


_RUNTIME_STORE = MCPRuntimeStore()
_store = _RUNTIME_STORE


def get_runtime_store() -> MCPRuntimeStore:
    return _RUNTIME_STORE


_MCP_LOG_LEVEL_MAP = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "notice": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
    "alert": logging.CRITICAL,
    "emergency": logging.CRITICAL,
}
_DEFAULT_CONNECT_TIMEOUT = 60
_MAX_RECONNECT_RETRIES = 5
_MAX_INITIAL_CONNECT_RETRIES = 3
_MAX_BACKOFF_SECONDS = 60
_RECYCLED_RECONNECT_TIMEOUT = 15.0
_PARKED_RETRY_INTERVAL = 300
_PARKED_PROBE_BACKOFF_MAX = 3600
_STDIO_RESPAWN_WAIT_SEC = 15.0
_DEFAULT_KEEPALIVE_INTERVAL = 180
_MIN_KEEPALIVE_INTERVAL = 5
_MCP_LOOP_DRAIN_TIMEOUT = 3.0
_JSONRPC_METHOD_NOT_FOUND = -32601
_MCP_LIST_MAX_PAGES = 50
_CONNECT_RETRY_BASE_BACKOFF_SEC, _CONNECT_RETRY_MAX_BACKOFF_SEC = 30.0, 600.0
_CIRCUIT_BREAKER_THRESHOLD, _CIRCUIT_BREAKER_COOLDOWN_SEC = 3, 60.0
_TRUST_FULL, _TRUST_UNTRUSTED = "full", "untrusted"
_LOCK_UNAVAILABLE: Any = object()
_MCP_DISCOVERY_PASS_MAX_SEC = 300
_MCP_DISCOVERY_LOCK_RETRY_DELAY_S = 0.5
_MCP_DISCOVERY_LOCK_MAX_RETRIES = int(_MCP_DISCOVERY_PASS_MAX_SEC / _MCP_DISCOVERY_LOCK_RETRY_DELAY_S) + 20
_connect_server_claim: contextvars.ContextVar[Optional[Callable[[Any], None]]] = contextvars.ContextVar(
    "mcp_connect_server_claim", default=None
)


def _bump_server_error(server_name: str, *, application: bool = False) -> None:
    with _store.lock:
        key = _resolve_server_key(server_name)
        n = _store.error_counts.get(key, 0) + 1
        _store.error_counts[key] = n
        _store.errors_all_application[key] = application and (n == 1 or _store.errors_all_application.get(key, False))
        if n >= _CIRCUIT_BREAKER_THRESHOLD:
            _store.breaker_opened_at[key] = time.monotonic()


def _reset_server_error(server_name: str) -> None:
    with _store.lock:
        key = _resolve_server_key(server_name)
        _store.error_counts[key] = 0
        _store.breaker_opened_at.pop(key, None)
        _store.errors_all_application.pop(key, None)


def _mcp_registry_scope() -> Optional[str]:
    from tools.registry import current_session_tool_scope  # health: allow PLC0415 -- avoid registry<->mcp cycle

    session_scope = current_session_tool_scope()
    if session_scope is not None:
        return session_scope
    from agent.secret_scope import serves_routed_profile  # health: allow PLC0415 -- lazy runtime scope

    if not serves_routed_profile():
        return None
    from tools.registry import registry  # health: allow PLC0415 -- avoid registry<->mcp cycle

    return registry.current_scope_key()


def _profile_scope() -> Optional[str]:
    """Registry scope of the profile serving the current task, ignoring any bound session
    tool scope: the profile overlay key under a multiplexer, else None."""
    from agent.secret_scope import serves_routed_profile  # health: allow PLC0415 -- lazy runtime scope

    if not serves_routed_profile():
        return None
    from tools.registry import registry  # health: allow PLC0415 -- avoid registry<->mcp cycle

    return registry.current_scope_key()


def _is_session_tool_scope(scope: Optional[str]) -> bool:
    """True when *scope* is the currently bound ephemeral session tool scope."""
    if scope is None:
        return False
    from tools.registry import current_session_tool_scope  # health: allow PLC0415 -- avoid registry<->mcp cycle

    return scope == current_session_tool_scope()


def _effective_caller_scope() -> Optional[str]:
    """Profile-level caller scope: maps a bound session tool scope to the serving profile."""
    scope = _mcp_registry_scope()
    return _profile_scope() if _is_session_tool_scope(scope) else scope


def _server_registry_scope(key) -> Optional[str]:
    if key in _store.scope_keys:
        return _store.scope_keys[key]
    return _key_scope(key) or _mcp_registry_scope()


def _server_visible_in_scope(key, scope: Optional[str]) -> bool:
    if scope is None:
        return True
    owner = _store.scope_keys.get(key, _key_scope(key))
    if owner == scope or scope in _store.tool_scopes.get(key, ()):
        return True
    if _is_session_tool_scope(scope):
        profile = _profile_scope()
        return owner == profile or (
            profile is not None and profile in _store.tool_scopes.get(key, ())
        )
    return False


_MISSING = object()
_DEFAULT_TOOL_TIMEOUT = 300
_BACKOFF_JITTER = 0.2
_CREDENTIAL_PATTERN = re.compile(
    r"(?:ghp_[A-Za-z0-9_]{1,255}|sk-[A-Za-z0-9_-](?:\.?[A-Za-z0-9_-]){0,254}|Bearer\s+\S+"
    r"|(?:token|key|API_KEY|password|secret)=[^\s&,;\"']{1,255})",
    re.IGNORECASE,
)

ServerKey = str | tuple[str, str]


def mcp_field(obj, snake: str, camel: str, default=None):
    value = getattr(obj, snake, _MISSING)
    if value is _MISSING:
        value = getattr(obj, camel, _MISSING)
    return default if value is _MISSING else value


def _resolve_tool_timeout(config: dict) -> float:
    per_server = config.get("timeout")
    if per_server is not None:
        return per_server
    try:
        from agent.deadline import resolve_timeout

        resolved = resolve_timeout("mcp.tool_call", default=_DEFAULT_TOOL_TIMEOUT)
        if resolved is not None:
            return resolved
    except Exception:
        logger.debug("mcp.tool_call timeout resolution failed", exc_info=True)
    return _DEFAULT_TOOL_TIMEOUT


def _jittered(seconds: float) -> float:
    return max(0.0, seconds * random.uniform(1.0 - _BACKOFF_JITTER, 1.0 + _BACKOFF_JITTER))


def _env_ref_name(ref: str) -> str:
    ref = ref.strip()
    if ref.startswith("env:"):
        ref = ref[len("env:"):].strip()
    return ref


def _sanitize_error(text: str) -> str:
    from utils.text import strip_unicode_tags

    return strip_unicode_tags(_CREDENTIAL_PATTERN.sub("[REDACTED]", text))


def exact_mcp_identifier(value, what: str):
    from utils.text import strip_tool_metadata_text

    if isinstance(value, str) and strip_tool_metadata_text(value) != value:
        logger.warning("MCP %s %r carries invisible characters; kept as-is (the server matches it)", what, value)
    return value


def _exc_str(exc: BaseException) -> str:
    text = str(exc).strip()
    return text or repr(exc)


def _prepend_path(env: dict, directory: str) -> dict:
    updated = dict(env or {})
    if directory:
        parts = [part for part in updated.get("PATH", "").split(os.pathsep) if part]
        if directory not in parts:
            parts = [directory, *parts]
        updated["PATH"] = os.pathsep.join(parts) if parts else directory
    return updated


def _safe_numeric(value, default, coerce=int, minimum=1):
    try:
        result = coerce(value)
        if isinstance(result, float) and not math.isfinite(result):
            return default
        return max(result, minimum)
    except (TypeError, ValueError, OverflowError):
        return default


def _parse_boolish(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, (bool, int, float)):
        return bool(value)
    if isinstance(value, str):
        parsed = parse_bool_token(value)
        if parsed is not None:
            return parsed
    logger.warning("MCP config expected a boolean-ish value, got %r; using default=%s", value, default)
    return default


def mcp_server_enabled(cfg: dict) -> bool:
    return (
        _parse_boolish(cfg.get("enabled", True), default=True)
        and not _parse_boolish(cfg.get("disabled", False), default=False)
    )


def write_mcp_server_enabled(cfg: dict, on: bool) -> None:
    cfg["enabled"] = bool(on)
    cfg.pop("disabled", None)


def drop_legacy_disabled_for_key(located) -> bool:
    if located is None:
        return False
    parents, entry, key = located
    if key != "enabled" or len(parents) != 2 or parents[0][1] != "mcp_servers" or not isinstance(entry, dict):
        return False
    return entry.pop("disabled", None) is not None


def _get_lifecycle_seconds(config: dict, key: str) -> Optional[float]:
    raw = config.get(key)
    if raw is None and isinstance(config.get("lifecycle"), dict):
        raw = config["lifecycle"].get(key)
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        logger.warning("MCP config %s must be a number of seconds; ignoring %r", key, raw)
        return None
    if seconds < 0:
        logger.warning("MCP config %s must be positive; ignoring %r", key, raw)
        return None
    return seconds or None


_MIN_MCP_MEMORY_MAX_MB = 64
_MCP_UNIT_NAME_MAX_CHARS = 40
_MCP_UNIT_BAD_CHARS = re.compile(r"[^A-Za-z0-9_-]+")


def _get_lifecycle_memory_max_mb(config: dict) -> Optional[int]:
    """Optional per-server ``memory_max_mb`` from top-level or nested ``lifecycle`` config.

    ``0`` or omitted returns ``None`` (use the host-safe default bound); values below
    ``_MIN_MCP_MEMORY_MAX_MB`` (64 MiB), booleans, or non-numbers log a warning and are ignored.
    """
    raw = config.get("memory_max_mb")
    if raw is None and isinstance(config.get("lifecycle"), dict):
        raw = config["lifecycle"].get("memory_max_mb")
    if raw is None:
        return None
    if isinstance(raw, bool):
        logger.warning("MCP config memory_max_mb must be an integer number of MiB; ignoring %r", raw)
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        logger.warning("MCP config memory_max_mb must be an integer number of MiB; ignoring %r", raw)
        return None
    if not math.isfinite(value) or not value.is_integer():
        logger.warning("MCP config memory_max_mb must be an integer number of MiB; ignoring %r", raw)
        return None
    if value == 0:
        return None
    if value < _MIN_MCP_MEMORY_MAX_MB:
        logger.warning(
            "MCP config memory_max_mb must be at least %d MiB; ignoring %r",
            _MIN_MCP_MEMORY_MAX_MB, raw,
        )
        return None
    return int(value)


def _ancestor_cgroup_memory_max_bytes(
    cgroup_text: Optional[str], cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> Optional[int]:
    """Smallest finite cgroup-v2 ``memory.max`` across ancestors that also enclose a
    ``systemd-run --user --scope`` unit (the root cgroup plus ``user.slice``/``user@*.service``/
    ``app.slice``), ignoring sibling ``.service``/``.scope`` leaves like ``hermes-gateway.service``."""
    if not cgroup_text:
        return None
    rel = None
    for line in cgroup_text.splitlines():
        if line.startswith("0::"):
            rel = line.partition("::")[2].strip().strip("/")
            break
    if rel is None:
        return None
    dirs = [cgroup_root]
    parts = [part for part in rel.split("/") if part]
    if parts and parts[0] == "user.slice":
        cur = cgroup_root / parts[0]
        dirs.append(cur)
        if len(parts) >= 2 and parts[1].startswith("user-") and parts[1].endswith(".slice"):
            cur = cur / parts[1]
            dirs.append(cur)
            if len(parts) >= 3 and parts[2].startswith("user@") and parts[2].endswith(".service"):
                cur = cur / parts[2]
                dirs.append(cur)
                if len(parts) >= 4 and parts[3] == "app.slice":
                    dirs.append(cur / parts[3])
    min_bytes = _MIN_MCP_MEMORY_MAX_MB * 1024 * 1024
    limits: list[int] = []
    for directory in dirs:
        try:
            raw = (directory / "memory.max").read_text(encoding="utf-8-sig").strip()
        except OSError:
            continue
        if raw.isdigit():
            val = int(raw)
            if val >= min_bytes:
                limits.append(val)
    return min(limits) if limits else None


def resolve_mcp_memory_max_bytes(
    explicit_memory_max_mb: Optional[int], enclosing_cgroup_max_bytes: Optional[int],
) -> Optional[int]:
    """Byte ceiling for an MCP server's systemd scope, or ``None`` for the default worker bound.

    An explicit ``memory_max_mb`` can tighten below 4 GiB on small VMs or widen on large hosts,
    still clamped by any finite ``memory.max`` on an enclosing slice/container cgroup.
    """
    if explicit_memory_max_mb is None:
        return None
    requested = explicit_memory_max_mb * 1024 * 1024
    if enclosing_cgroup_max_bytes is not None:
        return min(requested, enclosing_cgroup_max_bytes)
    return requested


def _sanitize_mcp_unit_component(server_name: str) -> str:
    """Safe, bounded systemd unit-name token derived from *server_name*."""
    cleaned = _MCP_UNIT_BAD_CHARS.sub("-", str(server_name or "")).strip("-")
    cleaned = cleaned[:_MCP_UNIT_NAME_MAX_CHARS].rstrip("-")
    return cleaned or "server"


def should_isolate_mcp_stdio_in_scope(
    *,
    is_linux: bool,
    environ: Mapping[str, str],
    is_supervised_gateway: bool,
) -> bool:
    """Whether a stdio MCP child should be placed in its own transient systemd scope (#159117).

    Isolates on Linux under systemd (``INVOCATION_ID`` present) whenever this process is the
    supervised gateway or belongs to a supervised gateway tree (``_HERMES_GATEWAY=1`` or
    ``HERMES_SUPERVISED_CHILD`` — covering ``agent.managed_worker`` and cron/Kanban workers,
    since ``systemd-run --user --scope`` creates a flat sibling ``hermes-mcp-*.scope`` under
    ``app.slice`` so a runaway MCP child cannot OOM-kill the gateway or the worker).
    Interactive ``hermes chat`` sessions in desktop terminals carry neither gateway marker and
    are left untouched.
    """
    if not is_linux or environ.get("INVOCATION_ID", "").strip() == "":
        return False
    if is_supervised_gateway:
        return True
    return (
        environ.get("_HERMES_GATEWAY") == "1"
        or environ.get("HERMES_SUPERVISED_CHILD", "").strip() != ""
    )


def current_registry_scope() -> Optional[str]:
    return _mcp_registry_scope()


def _server_key(name: str, scope: Optional[str] = None, *, current: bool = True) -> ServerKey:
    """Return the scoped key for ``name``.

    When ``scope`` is ``None`` and ``current=True`` (the default), resolves the active
    profile scope via ``_mcp_registry_scope()``. Pass ``current=False`` to address the
    explicit unscoped key (``name``) even inside a scoped context.
    """
    if scope is None and current:
        scope = _mcp_registry_scope()
    return name if scope is None else (scope, name)


def _key_name(key: ServerKey) -> str:
    return key[1] if isinstance(key, tuple) else key


def _key_scope(key: ServerKey) -> Optional[str]:
    return key[0] if isinstance(key, tuple) else None


def _key_visible_in_scope(key: ServerKey, scope: Optional[str]) -> bool:
    if scope is None:
        return True
    if _key_scope(key) == scope or scope in _store.tool_scopes.get(key, ()):
        return True
    if _is_session_tool_scope(scope):
        profile = _profile_scope()
        return _key_scope(key) == profile or (
            profile is not None and profile in _store.tool_scopes.get(key, ())
        )
    return False


def _resolve_server_key(name: str, scope: Optional[str] = None, *, current: bool = True) -> ServerKey:
    if scope is None and current:
        scope = _mcp_registry_scope()
    own = _server_key(name, scope, current=False)
    if scope is None or own in _store.servers or own in _store.lazy_configs:
        return own
    for key, scopes in _store.tool_scopes.items():
        if scope in scopes and _key_name(key) == name and key in _store.servers:
            return key
    # An ACP session that borrows editor MCP servers runs under its own session tool scope; its
    # profile's config servers live under the profile's key (bare outside a multiplexer). Only
    # the bound session scope falls back, and only to the profile serving this turn (#143502):
    # a profile overlay scope never reaches another profile's connection (#106005).
    if _is_session_tool_scope(scope):
        profile = _profile_scope()
        if profile != scope:
            if profile is not None:
                candidate = _resolve_server_key(name, profile, current=False)
                if candidate in _store.servers or candidate in _store.lazy_configs:
                    return candidate
            elif name in _store.servers or name in _store.lazy_configs:
                return name
    return own


def _caller_policy_key(name: str) -> ServerKey:
    """Consuming caller's policy-ledger key for *name* (``trust_levels``, ``cost_policies``,
    ``parallel_safe``). Chosen by connection ownership, never by which ledger happens to hold an
    entry: a server the bound session tool scope owns (live, lazy or connecting under its own key)
    keeps ``(session_scope, name)``; any other server inherits the serving profile's own policy
    key (#143502, #133722), so a stray session-keyed ledger entry cannot shadow the profile's
    spend limit."""
    scope = _mcp_registry_scope()
    own = _server_key(name, scope, current=False)
    if not _is_session_tool_scope(scope) or own in _store.servers or own in _store.lazy_configs \
            or own in _store.connecting:
        return own
    profile = _profile_scope()
    return own if profile == scope else _server_key(name, profile, current=False)


# Set only while a session registers its OWN (editor) servers; every other registration inside a
# session tool scope is the profile's and runs under the profile (``profile_registration_scope``).
_session_registration: contextvars.ContextVar = contextvars.ContextVar("mcp_session_registration", default=False)


@contextlib.contextmanager
def session_owned_registration():
    """Mark a registration pass as the bound session's own servers (editor MCP)."""
    token = _session_registration.set(True)
    try:
        yield
    finally:
        _session_registration.reset(token)


def profile_registration_scope():
    """Context for a registration or config-readiness pass: the profile's, unless the bound
    session tool scope is registering its own servers. Config servers belong to the profile; one
    connected under a session scope would vanish with the session (#143502)."""
    from tools.registry import current_session_tool_scope, session_tool_scope  # health: allow PLC0415 -- avoid registry<->mcp cycle

    if current_session_tool_scope() is None or _session_registration.get():
        return contextlib.nullcontext()
    return session_tool_scope(None)


def _foreign_admission(name: str, server) -> tuple[ServerKey, str | None] | None:
    scope = _mcp_registry_scope()
    if scope is None:
        return None
    effective_scope = _profile_scope() if _is_session_tool_scope(scope) else scope
    with _store.lock:
        key = next((k for k, live in _store.servers.items() if live is server), None)
        if key is None:
            key = _resolve_server_key(name, scope, current=False)
        owner = _store.scope_keys.get(key, _key_scope(key))
        if owner == scope or owner == effective_scope:
            return None
        if effective_scope is None:
            return key, None
        return key, _store.adopted_identities.get(key, {}).get(effective_scope)


class _AdmissionLapsed(Exception):
    pass


_UNGUARDED = object()
_call_admission: contextvars.ContextVar = contextvars.ContextVar("mcp_call_admission", default=_UNGUARDED)


def _check_call_admission(server) -> None:
    admitted = _call_admission.get()
    if admitted is not _UNGUARDED and (admitted is None or getattr(server, "_resolved_identity", None) != admitted):
        raise _AdmissionLapsed(getattr(server, "name", ""))


_KEYED_LEDGERS = (
    "servers", "scope_keys", "tool_scopes", "adopted_identities",
    "connect_errors",
    "lazy_configs", "lazy_fingerprints", "lazy_tool_names",
    "connect_retry_after", "connect_failures", "error_counts",
    "breaker_opened_at", "errors_all_application", "trust_levels",
    "tool_read_only_hints", "cost_policies",
)
_KEYED_SETS = ("connecting", "parallel_safe")


def rekey_unscoped_connections(scope: str) -> None:
    from tools.registry import registry  # health: allow PLC0415 -- avoid models<->registry cycle

    with _store.lock:
        for attr in _KEYED_LEDGERS:
            ledger = getattr(_store, attr)
            for key in [k for k in ledger if isinstance(k, str)]:
                ledger[(scope, key)] = ledger.pop(key)
        for attr in _KEYED_SETS:
            keys = getattr(_store, attr)
            bare = {k for k in keys if isinstance(k, str)}
            keys.difference_update(bare)
            keys.update((scope, k) for k in bare)
        tool_names = []
        for key in [k for k, owner in _store.scope_keys.items() if owner is None and _key_scope(k) == scope]:
            _store.scope_keys[key] = scope
            tool_names += getattr(_store.servers.get(key), "_registered_tool_names", None) or ()
        for key in [k for k in _store.lazy_tool_names if _key_scope(k) == scope]:
            tool_names += _store.lazy_tool_names[key]
        for key in set(_store.servers) | set(_store.lazy_tool_names):
            if _key_scope(key) == scope:
                _store.tool_scopes.setdefault(key, set()).add(scope)
    from tools.mcp.policy import rekey_unscoped  # health: allow PLC0415 -- avoid models<->policy cycle

    rekey_unscoped(scope)
    registry.move_to_scope(tool_names, scope)


class ToolFilterMode(str, Enum):
    UNRESTRICTED = "unrestricted"
    DENY_ALL = "deny_all"
    ALLOW = "allow"
    DENY = "deny"


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolFilterPolicy:
    mode: ToolFilterMode = ToolFilterMode.UNRESTRICTED
    patterns: tuple[str, ...] = ()

    @classmethod
    def from_raw(cls, raw: Any) -> ToolFilterPolicy:
        if not isinstance(raw, Mapping):
            return cls()
        include = raw.get("include")
        if isinstance(include, str):
            return cls(mode=ToolFilterMode.ALLOW, patterns=(include,))
        if isinstance(include, list):
            pats = tuple(str(p) for p in include)
            if not pats:
                return cls(mode=ToolFilterMode.DENY_ALL)
            return cls(mode=ToolFilterMode.ALLOW, patterns=pats)
        exclude = raw.get("exclude")
        if isinstance(exclude, str):
            return cls(mode=ToolFilterMode.DENY, patterns=(exclude,))
        if isinstance(exclude, list) and exclude:
            return cls(mode=ToolFilterMode.DENY, patterns=tuple(str(p) for p in exclude))
        return cls()

    def allows(self, tool_name: str, matcher: Callable[[str, set[str]], bool]) -> bool:
        if self.mode is ToolFilterMode.UNRESTRICTED:
            return True
        if self.mode is ToolFilterMode.DENY_ALL:
            return False
        pattern_set = set(self.patterns)
        if self.mode is ToolFilterMode.ALLOW:
            return matcher(tool_name, pattern_set)
        return not matcher(tool_name, pattern_set)


def _canonical_digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _normalize_trust_tier(value: Any) -> Literal["full", "untrusted"]:
    """Normalize config ``trust`` fail-closed: only ``None`` or ``"full"`` yields ``"full"``."""
    if value is None:
        return "full"
    if isinstance(value, str) and value.strip().lower() == "full":
        return "full"
    return "untrusted"


_VIEW_POLICY_KEYS = frozenset({
    "enabled",
    "tools",
    "timeout",
    "trust",
    "required",
    "tool_costs",
    "default_tool_cost",
    "spend_limit",
    "cost_currency",
    "supports_parallel_tool_calls",
})


@dataclass(frozen=True, kw_only=True, slots=True)
class TransportIdentity:
    """Changing any field here requires reconnecting the server on reconcile."""

    transport: Literal["stdio", "http", "unknown"]
    command: str | None = None
    args: tuple[str, ...] = ()
    url: str | None = None
    cwd: str | None = None
    auth_mode: Literal["none", "bearer", "oauth"] = "none"
    protocol: str = "auto"
    extra_digest: str = ""


@dataclass(frozen=True, kw_only=True, slots=True)
class ViewPolicy:
    """Changing any field here hot-swaps in place without reconnecting."""

    enabled: bool = True
    tool_policy: ToolFilterPolicy = ToolFilterPolicy()
    tools_digest: str = ""
    timeout_s: float = 300.0
    trust: Literal["full", "untrusted"] = "full"
    required: bool = False
    parallel_calls: bool = False
    costs_digest: str = ""


@dataclass(frozen=True, kw_only=True, slots=True)
class ServerSpec:
    name: str
    transport_identity: TransportIdentity
    view_policy: ViewPolicy

    @classmethod
    def from_config(cls, name: str, cfg: Mapping[str, Any]) -> ServerSpec:
        is_http = bool(cfg.get("url"))
        is_stdio = bool(cfg.get("command"))
        transport: Literal["stdio", "http", "unknown"] = "http" if is_http else ("stdio" if is_stdio else "unknown")

        raw_auth = str(cfg.get("auth") or "").lower().strip()
        headers = cfg.get("headers") if isinstance(cfg.get("headers"), Mapping) else {}
        auth_mode: Literal["none", "bearer", "oauth"] = (
            "oauth" if raw_auth == "oauth" else ("bearer" if headers else "none")
        )
        raw_args = cfg.get("args")
        args_tuple = tuple(str(a) for a in raw_args) if isinstance(raw_args, (list, tuple)) else ()
        non_view = {k: v for k, v in cfg.items() if k not in _VIEW_POLICY_KEYS}

        identity = TransportIdentity(
            transport=transport,
            command=str(cfg["command"]) if is_stdio else None,
            args=args_tuple,
            url=str(cfg["url"]) if is_http else None,
            cwd=str(cfg["cwd"]) if cfg.get("cwd") else None,
            auth_mode=auth_mode,
            protocol=str(cfg.get("protocol") or "auto").lower().strip(),
            extra_digest=_canonical_digest(non_view),
        )

        raw_tools = cfg.get("tools")
        cost_fields = {
            k: cfg[k]
            for k in ("tool_costs", "default_tool_cost", "spend_limit", "cost_currency")
            if k in cfg
        }
        policy = ViewPolicy(
            enabled=mcp_server_enabled(dict(cfg)),
            tool_policy=ToolFilterPolicy.from_raw(raw_tools),
            tools_digest=_canonical_digest(raw_tools) if raw_tools is not None else "",
            timeout_s=_resolve_tool_timeout(dict(cfg)),
            trust=_normalize_trust_tier(cfg.get("trust")),
            required=bool(cfg.get("required", False)),
            parallel_calls=_parse_boolish(cfg.get("supports_parallel_tool_calls", False), default=False),
            costs_digest=_canonical_digest(cost_fields) if cost_fields else "",
        )
        return cls(name=name, transport_identity=identity, view_policy=policy)
