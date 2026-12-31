"""Terminal backends and the terminal output hook.

A provider's ``create_environment`` returns ``sandbox.open(...)``. A ``HostSandbox`` (this host's files) and a
``ShellBackend`` (a sandbox reached through a local command) work in both plugin isolation modes: under
``plugins.isolation: host`` Hermes runs the shell and calls the sandbox in the plugin host. A
``ScriptBackend`` streams a live process handle, so it runs in-process only.
"""

import importlib
from typing import TYPE_CHECKING

from .hooks import terminal as _hooks

if TYPE_CHECKING:
    from agent.terminal_env_provider import (
        HostLaunch,
        HostSandbox,
        ProcessHandle,
        SandboxMount,
        ScriptBackend,
        ShellBackend,
        ShellPolicy,
        ShellScript,
        TerminalEnvironment,
        TerminalEnvironmentProvider,
    )

    # Declared here for type checkers and the SDK reference. At runtime each is core's own object (_HOMES).
    DEFAULT_SANDBOX_IMAGE: str
    """The image container backends use unless the user pins one."""

    SCRATCH_DIR_MARKER_ENV: str
    """The variable naming the scratch directory Hermes gives commands."""

    SCRATCH_TMP_ENV_VARS: tuple[str, ...]
    """The temporary-directory variables Hermes points at that scratch directory."""

    class EnvironmentConnectionError(RuntimeError):
        """The backend cannot be reached. Raised from ``create_environment``, the agent gets `reason` and
        `retry_hint` as a degraded result and the next command creates the environment again."""

        reason: str
        retry_hint: str

        def __init__(self, reason: str, *, retry_hint: str = "") -> None: ...

    def sanitize_task_id_for_path(task_id: str) -> str:
        """The directory name core's backends use for a task's sandbox. A rewritten ID carries a digest to stay distinct."""
        ...

__all__ = [
    "DEFAULT_SANDBOX_IMAGE",
    "SCRATCH_DIR_MARKER_ENV",
    "SCRATCH_TMP_ENV_VARS",
    "EnvironmentConnectionError",
    "HostLaunch",
    "HostSandbox",
    "ProcessHandle",
    "SandboxMount",
    "ScriptBackend",
    "ShellBackend",
    "ShellPolicy",
    "ShellScript",
    "TerminalEnvironment",
    "TerminalEnvironmentProvider",
    "sanitize_task_id_for_path",
    "transform_output",
]

_HOMES = {
    "DEFAULT_SANDBOX_IMAGE": "hermes_cli.config_defaults",
    "EnvironmentConnectionError": "terminal_backends.environment",
    "SCRATCH_DIR_MARKER_ENV": "hermes_constants",
    "SCRATCH_TMP_ENV_VARS": "hermes_constants",
    "sanitize_task_id_for_path": "terminal_backends.path_utils",
}

transform_output = _hooks.transform_output
"""The `terminal.transform_output` hook target. Return `ReplaceOutput` to change captured command output."""


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_HOMES.get(name, "agent.terminal_env_provider")), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
