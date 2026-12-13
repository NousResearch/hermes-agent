"""Platform adapters for messaging integrations (receive, send, auth, media)."""

from importlib import import_module

# Keep lightweight submodule imports (e.g. ``gateway.platforms._shared``) from pulling in
# ``gateway.platforms.base`` + ``gateway.session`` during plugin discovery.
_EXPORTS = {
    "BasePlatformAdapter": ".base",
    "SendResult": ".base",
    "MessageEvent": ".event",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
