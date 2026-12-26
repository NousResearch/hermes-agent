"""Transport registry for provider response normalization.
    transport = get_transport("anthropic_messages")
    result = transport.normalize_response(raw_response)"""

import contextlib
import importlib

from agent.transports.types import (
    NormalizedResponse,
    ToolCall,
    Usage,
    build_tool_call,
    map_finish_reason,
)

_REGISTRY: dict = {}
_discovered: bool = False
_TRANSPORT_MODULES = ("anthropic", "codex", "chat_completions", "bedrock")


def _normalize_api_mode(api_mode: object) -> str | None:
    if not isinstance(api_mode, str):
        return None
    normalized = api_mode.strip().lower()
    return normalized or None


def _ensure_discovered() -> None:
    if not _discovered:
        _discover_transports()


def _has_transport_locked(mode: str) -> bool:
    """Check whether *mode* (already normalized) is registered in ``_REGISTRY``.

    Callers must hold ``agent.delegated_runtime._LOCK``.
    """
    return any(
        _normalize_api_mode(existing) == mode
        for existing in _REGISTRY
    )


def register_transport(api_mode: str, transport_cls: type) -> None:
    """Register a transport class for an api_mode string.

    Raises ``ValueError`` if *api_mode* is empty/non-string or is already
    registered as a delegated runtime.
    """
    mode = _normalize_api_mode(api_mode)
    if mode is None:
        raise ValueError("api_mode must be a non-empty string")
    from agent.delegated_runtime import _LOCK, is_delegated_runtime

    with _LOCK:
        if is_delegated_runtime(mode):
            raise ValueError(f"API mode {api_mode!r} is already registered as a delegated runtime")
        _REGISTRY[mode] = transport_cls


def get_transport(api_mode: str):
    """Return a transport instance for ``api_mode``, or None so callers can fall back to the legacy path."""
    mode = _normalize_api_mode(api_mode)
    if mode is None:
        return None
    # A directly-imported transport leaves the registry partial; (re)discover on first use and on misses.
    from agent.delegated_runtime import _LOCK

    with _LOCK:
        cls = _REGISTRY.get(mode) or _REGISTRY.get(api_mode)
    if not _discovered or cls is None:
        _discover_transports()
        with _LOCK:
            cls = _REGISTRY.get(mode) or _REGISTRY.get(api_mode)
    return None if cls is None else cls()


def _discover_transports() -> None:
    """Import all transport modules to trigger auto-registration."""
    global _discovered
    _discovered = True
    for name in _TRANSPORT_MODULES:
        with contextlib.suppress(ImportError):
            importlib.import_module(f"agent.transports.{name}")


def registered_api_modes() -> frozenset:
    """Every api_mode with a registered transport, in-tree and plugin-supplied.

    ``register_transport`` is the public seam for a provider plugin that speaks
    its own dialect, but the api_mode gates elsewhere are closed literals — a
    plugin's mode was rejected there and rewritten to ``chat_completions``, with
    the dialect translation dropped and no error raised. Callers that validate an
    api_mode use this so a registered transport is accepted on every path.
    Discovers first, so a cold registry never reports an empty set.
    """
    _ensure_discovered()
    from agent.delegated_runtime import _LOCK

    with _LOCK:
        return frozenset(_REGISTRY)
