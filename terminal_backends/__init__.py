"""Hermes execution environment backends: one BaseEnvironment ABC for running shell commands
in a specific context (local, Docker, SSH, Modal direct/Nous-managed, Daytona, Vercel Sandbox;
plugin backends register through ``agent.terminal_env_registry``). ``terminal_tool._create_environment``
selects the backend from TERMINAL_ENV."""

from importlib import import_module

from hermes_agent.compat.loaded_modules import rebind_loaded_modules

rebind_loaded_modules(__name__)

# Defer ``terminal_backends.environment`` (~70 ms via tools.results / agent.model_metadata)
# so light submodules (hosted_scope, config, local_env_policy) stay cheap to import.
_LAZY_EXPORTS = {"BaseEnvironment": ".environment"}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str):
    module = _LAZY_EXPORTS.get(name)
    if module is not None:
        value = getattr(import_module(module, __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
