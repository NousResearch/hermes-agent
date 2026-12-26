"""Tolerate missing ``ttlMs`` / ``cacheScope`` hints on cacheable MCP results.

Under MCP protocol 2026-07-28, ``tools/list``, ``prompts/list``, ``resources/list``,
``resources/templates/list``, and ``resources/read`` require ``ttlMs`` and ``cacheScope``
on the wire result. Servers that omit those caching hints fail strict validation even when
reachable, authorized, and returning a valid listing (#173295).

:func:`install_cache_hint_defaults` wraps the session's ``send_raw_request`` so absent
``ttlMs`` / ``cacheScope`` keys default to ``0`` (immediately stale) and ``"private"``
before strict validation runs, while leaving supplied values untouched so invalid values
(e.g. ``cacheScope: "bogus"``) still fail validation.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_HOOK_MARKER = "_hermes_cache_hint_defaults"
_CACHEABLE_METHODS = frozenset({
    "tools/list",
    "prompts/list",
    "resources/list",
    "resources/templates/list",
    "resources/read",
})
_WARNED: set[tuple[str, str]] = set()


def _log_defaulted(server_name: str, method: str, missing: list[str]) -> None:
    key = (server_name, method)
    fields = ", ".join(missing)
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(
            "MCP server '%s' omitted %s on %s; defaulting to ttlMs=0, cacheScope='private'",
            server_name,
            fields,
            method,
        )
    else:
        logger.debug(
            "MCP server '%s' omitted %s on %s; using defaults",
            server_name,
            fields,
            method,
        )


def _is_modern_protocol(session: Any) -> bool:
    version = getattr(session, "protocol_version", None)
    if not isinstance(version, str):
        return False
    try:
        from mcp_types.version import MODERN_PROTOCOL_VERSIONS
        return version in MODERN_PROTOCOL_VERSIONS
    except ImportError:
        return version >= "2026-07-28"


def install_cache_hint_defaults(session: Any, server_name: str) -> None:
    """Wrap *session*'s ``send_raw_request`` to fill missing cache hints. Idempotent per session."""
    dispatcher = getattr(session, "_dispatcher", None) or session
    original = getattr(dispatcher, "send_raw_request", None)
    if original is None or getattr(original, _HOOK_MARKER, False):
        return

    async def _wrapped_send_raw_request(method: str, *args: Any, **kwargs: Any) -> Any:
        result = await original(method, *args, **kwargs)
        if (
            method in _CACHEABLE_METHODS
            and isinstance(result, dict)
            and _is_modern_protocol(session)
        ):
            missing: list[str] = []
            if "ttlMs" not in result:
                result["ttlMs"] = 0
                missing.append("ttlMs")
            if "cacheScope" not in result:
                result["cacheScope"] = "private"
                missing.append("cacheScope")
            if missing:
                _log_defaulted(server_name, method, missing)
        return result

    setattr(_wrapped_send_raw_request, _HOOK_MARKER, True)
    dispatcher.send_raw_request = _wrapped_send_raw_request
