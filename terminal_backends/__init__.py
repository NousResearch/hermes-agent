"""Hermes execution environment backends: one BaseEnvironment ABC for running shell commands
in a specific context (local, Docker, SSH, Modal direct/Nous-managed, Daytona, Vercel Sandbox;
plugin backends register through ``agent.terminal_env_registry``). ``terminal_tool._create_environment``
selects the backend from TERMINAL_ENV.

``BaseEnvironment`` and ``environment`` are resolved on first use (PEP 562): importing them here made
every light module of this package (``terminal_scope``, ``env_passthrough``) load the whole
environment stack, which ``hermes skills list`` paid for on every start."""

import importlib
from typing import TYPE_CHECKING, Any

from hermes_agent.compat.loaded_modules import rebind_loaded_modules

rebind_loaded_modules(__name__)

if TYPE_CHECKING:
    from terminal_backends.environment import BaseEnvironment

__all__ = ["BaseEnvironment"]


def __getattr__(name: str) -> Any:
    if name not in ("BaseEnvironment", "environment"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module("terminal_backends.environment")
    value = module if name == "environment" else module.BaseEnvironment
    globals()[name] = value
    return value
