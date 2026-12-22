"""Terminal backends and the terminal output hook.

A provider's ``create_environment`` returns ``sandbox.open(...)``. A ``HostSandbox`` works in both
plugin isolation modes: under ``plugins.isolation: host`` Hermes runs the shell and calls the sandbox
in the plugin host. A ``ScriptBackend`` streams a live process handle, so it runs in-process only.
"""

import importlib
from typing import TYPE_CHECKING

from .hooks import terminal as _hooks

if TYPE_CHECKING:
    from agent.terminal_env_provider import (
        HostLaunch,
        HostSandbox,
        ProcessHandle,
        ScriptBackend,
        ShellPolicy,
        ShellScript,
        TerminalEnvironment,
        TerminalEnvironmentProvider,
    )

__all__ = [
    "HostLaunch",
    "HostSandbox",
    "ProcessHandle",
    "ScriptBackend",
    "ShellPolicy",
    "ShellScript",
    "TerminalEnvironment",
    "TerminalEnvironmentProvider",
    "transform_output",
]

transform_output = _hooks.transform_output
"""The `terminal.transform_output` hook target. Return `ReplaceOutput` to change captured command output."""


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module("agent.terminal_env_provider"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
