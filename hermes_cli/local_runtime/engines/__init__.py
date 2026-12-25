"""Pluggable local inference engines.

Hermes manages one local inference server per session. Which server — llama.cpp's ``llama-server``,
mirai/uzu, or any other OpenAI-compatible engine — is an ``EngineStrategy`` here, selected by name.
The supervisor and binary resolver drive the selected strategy and know nothing about which engine
it is, so adding an engine never edits them: write a strategy, call ``register_engine``.

- ``base``     — the ``EngineStrategy`` protocol and its ``EngineSpec`` / ``LaunchContext`` /
                 ``LaunchPlan`` dataclasses.
- ``registry`` — ``register_engine`` / ``get_engine_strategy`` / ``list_engines`` (extension point).
- ``llamacpp`` — the built-in llama.cpp strategy (the default engine).

Names resolve on first access, matching the parent package: a shipped updater may import a submodule
from the new checkout while still holding older first-party modules, so eager re-export is avoided.
"""

from importlib import import_module

_EXPORTS = {
    "base": ("EngineSpec", "EngineStrategy", "LaunchContext", "LaunchPlan"),
    "registry": ("EngineConflictError", "all_engine_aliases", "get_engine_strategy",
                 "list_engines", "register_engine", "resolve_engine_name"),
    "llamacpp": ("DefaultRouterStrategy", "LlamaCppStrategy", "LLAMACPP_ALIASES",
                 "LLAMACPP_BACKEND_PACKAGES"),
}
_SOURCE = {name: module for module, names in _EXPORTS.items() for name in names}


def __getattr__(name: str):
    module = _SOURCE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
