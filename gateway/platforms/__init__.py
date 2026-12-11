"""Platform adapters for messaging integrations (receive, send, auth, media).

The surface is exported lazily (PEP 562): ``base`` pulls in the session and compression stack
(~250 modules), and a deferred platform plugin's client tools import light siblings such as
``_shared`` during every plugin discovery, in processes that never build an adapter.
"""

import importlib

# name -> module owning it: the single source of truth for __all__ and __getattr__.
_LAZY_EXPORTS: dict[str, str] = {
    "BasePlatformAdapter": "gateway.platforms.base",
    "MessageEvent": "gateway.platforms.event",
    "SendResult": "gateway.platforms.base",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str):
    """Resolve and cache a public name on first access (PEP 562)."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
