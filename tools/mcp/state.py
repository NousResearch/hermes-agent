"""Shared MCP helpers, profile-scope key helpers, and admission guards."""

from __future__ import annotations

import contextvars
import logging
import math
import os
import random
import re
from typing import Any, Optional

logger = logging.getLogger("tools.mcp.client")


class _OriginProxy:
    __slots__ = ()

    def __getattr__(self, name: str):
        from tools.mcp import client as mcp_tool

        return getattr(mcp_tool, name)


_core = _OriginProxy()
_MISSING = object()
_DEFAULT_TOOL_TIMEOUT = 300
_BACKOFF_JITTER = 0.2
_CREDENTIAL_PATTERN = re.compile(
    r"(?:ghp_[A-Za-z0-9_]{1,255}|sk-[A-Za-z0-9_-](?:\.?[A-Za-z0-9_-]){0,254}|Bearer\s+\S+"
    r"|(?:token|key|API_KEY|password|secret)=[^\s&,;\"']{1,255})",
    re.IGNORECASE,
)
_TRUE_WORDS = frozenset({"true", "1", "yes", "on"})
_FALSE_WORDS = frozenset({"false", "0", "no", "off"})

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
        lowered = value.strip().lower()
        if lowered in _TRUE_WORDS:
            return True
        if lowered in _FALSE_WORDS:
            return False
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


def current_registry_scope() -> Optional[str]:
    return _core._mcp_registry_scope()


def _server_key(name: str, scope: Optional[str] = None, *, current: bool = True) -> ServerKey:
    """Return the scoped key for ``name``.

    When ``scope`` is ``None`` and ``current=True`` (the default), resolves the active
    profile scope via ``_mcp_registry_scope()``. Pass ``current=False`` to address the
    explicit unscoped key (``name``) even inside a scoped context.
    """
    if scope is None and current:
        scope = _core._mcp_registry_scope()
    return name if scope is None else (scope, name)


def _key_name(key: ServerKey) -> str:
    return key[1] if isinstance(key, tuple) else key


def _key_scope(key: ServerKey) -> Optional[str]:
    return key[0] if isinstance(key, tuple) else None


def _key_visible_in_scope(key: ServerKey, scope: Optional[str]) -> bool:
    if scope is None:
        return True
    return _key_scope(key) == scope or scope in _core._server_tool_scopes.get(key, ())


def _resolve_server_key(name: str, scope: Optional[str] = None, *, current: bool = True) -> ServerKey:
    if scope is None and current:
        scope = _core._mcp_registry_scope()
    own = _server_key(name, scope, current=False)
    if scope is None or own in _core._servers or own in _core._lazy_server_configs:
        return own
    for key, scopes in _core._server_tool_scopes.items():
        if scope in scopes and _key_name(key) == name and key in _core._servers:
            return key
    return own


def _foreign_admission(name: str, server) -> tuple[ServerKey, str | None] | None:
    scope = _core._mcp_registry_scope()
    if scope is None:
        return None
    with _core._lock:
        key = next((k for k, live in _core._servers.items() if live is server), None)
        if key is None:
            key = _resolve_server_key(name, scope, current=False)
        if _key_scope(key) == scope or _core._server_scope_keys.get(key) == scope:
            return None
        return key, _core._server_adopted_identities.get(key, {}).get(scope)


class _AdmissionLapsed(Exception):
    pass


_UNGUARDED = object()
_call_admission: contextvars.ContextVar = contextvars.ContextVar("mcp_call_admission", default=_UNGUARDED)


def _check_call_admission(server) -> None:
    admitted = _call_admission.get()
    if admitted is not _UNGUARDED and (admitted is None or getattr(server, "_resolved_identity", None) != admitted):
        raise _AdmissionLapsed(getattr(server, "name", ""))


_KEYED_LEDGERS = (
    "_servers", "_server_scope_keys", "_server_tool_scopes", "_server_adopted_identities",
    "_server_connect_errors",
    "_lazy_server_configs", "_lazy_server_fingerprints", "_lazy_server_tool_names",
    "_server_connect_retry_after", "_server_connect_failures", "_server_error_counts",
    "_server_breaker_opened_at", "_server_errors_all_application", "_server_trust_levels",
    "_tool_read_only_hints", "_server_cost_policies",
)
_KEYED_SETS = ("_server_connecting", "_parallel_safe_servers")


def rekey_unscoped_connections(scope: str) -> None:
    from tools.registry import registry

    with _core._lock:
        for attr in _KEYED_LEDGERS:
            ledger = getattr(_core, attr)
            for key in [k for k in ledger if isinstance(k, str)]:
                ledger[(scope, key)] = ledger.pop(key)
        for attr in _KEYED_SETS:
            keys = getattr(_core, attr)
            bare = {k for k in keys if isinstance(k, str)}
            keys.difference_update(bare)
            keys.update((scope, k) for k in bare)
        tool_names = []
        for key in [k for k, owner in _core._server_scope_keys.items() if owner is None and _key_scope(k) == scope]:
            _core._server_scope_keys[key] = scope
            tool_names += getattr(_core._servers.get(key), "_registered_tool_names", None) or ()
        for key in [k for k in _core._lazy_server_tool_names if _key_scope(k) == scope]:
            tool_names += _core._lazy_server_tool_names[key]
        for key in set(_core._servers) | set(_core._lazy_server_tool_names):
            if _key_scope(key) == scope:
                _core._server_tool_scopes.setdefault(key, set()).add(scope)
    from tools.mcp.costs import rekey_unscoped

    rekey_unscoped(scope)
    registry.move_to_scope(tool_names, scope)
