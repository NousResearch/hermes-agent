"""Terminal provider adapters for host sandboxes and remote shell transports."""

import os
from dataclasses import dataclass
from pathlib import Path

from agent.terminal_env_provider import (
    HostLaunch,
    HostSandbox,
    ProcessHandle,
    ScriptBackend,
    ShellScript,
    TerminalEnvironment,
)
from hermes_cli.plugin_host_wire import restore
from hermes_cli.plugin_isolation import HOST_PROCESS_ENV
from terminal_backends.environment import BaseEnvironment
from terminal_backends.local import LocalEnvironment

HOSTED_REFUSAL = ("{what} cannot cross the plugin host (plugins.isolation: host): only an environment from "
                  "HostSandbox.open can. Set plugins.isolation: in_process to use this backend.")


class SandboxedShell(LocalEnvironment):
    uses_host_filesystem = False

    def __init__(self, sandbox: HostSandbox, cwd: str, timeout: int, scratch: str, persistent: bool) -> None:
        self._shell_policy = sandbox
        self._sandbox = sandbox
        if not Path(scratch).is_absolute() or not Path(scratch).is_dir():
            raise ValueError("Host sandbox scratch must be an existing absolute directory")
        self._scratch = scratch
        super().__init__(cwd, timeout, persistent=persistent)

    def get_temp_dir(self) -> str:
        return self._scratch

    def _launch_prefix(self, launch: HostLaunch) -> tuple[str, ...]:
        prefix = self._sandbox.prefix(launch)
        if not isinstance(prefix, tuple) or not prefix:
            raise ValueError("Sandbox prefix must be a nonempty tuple of argv words")
        return prefix

    def cleanup(self) -> None:
        try:
            super().cleanup()
        finally:
            self._sandbox.close()


class TransportShell(BaseEnvironment):
    def __init__(self, backend: ScriptBackend, cwd: str, timeout: int, scratch: str, persistent: bool) -> None:
        self._shell_policy = backend
        self._backend = backend
        if not scratch:
            raise ValueError("A backend scratch directory is required")
        self._scratch = scratch
        super().__init__(cwd, timeout, persist_env=persistent)
        self.init_session()

    def get_temp_dir(self) -> str:
        return self._scratch

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120,
                  stdin_data: str | None = None) -> ProcessHandle:
        return self._backend.start(ShellScript(cmd_string, login, timeout, stdin_data))

    def cleanup(self) -> None:
        try:
            self.stop_all_processes()
        finally:
            self._backend.close()


@dataclass(frozen=True, slots=True)
class SandboxOpening:
    """``HostSandbox.open`` inside the plugin host: Hermes starts the shell around the hosted sandbox."""

    sandbox: HostSandbox
    cwd: str
    timeout: int
    scratch: str
    persistent: bool

    def execute(self, *args: object, **kwargs: object) -> dict[str, object]:
        raise RuntimeError("This shell starts in Hermes: return the opened environment from create_environment")

    def get_temp_dir(self) -> str:
        return self.scratch

    def cleanup(self) -> None:
        self.sandbox.close()


def _in_plugin_host() -> bool:
    return os.environ.get(HOST_PROCESS_ENV) == "1"


def open_sandbox(sandbox: HostSandbox, cwd: str, timeout: int, scratch: str, persistent: bool) -> TerminalEnvironment:
    if _in_plugin_host():
        return SandboxOpening(sandbox, cwd, timeout, scratch, persistent)
    return SandboxedShell(sandbox, cwd, timeout, scratch, persistent)


def open_transport(backend: ScriptBackend, cwd: str, timeout: int, scratch: str,
                   persistent: bool) -> TerminalEnvironment:
    if _in_plugin_host():
        raise ValueError(HOSTED_REFUSAL.format(what=f"ScriptBackend {type(backend).__name__}, whose process "
                                                    "handles stream from the plugin host,"))
    return TransportShell(backend, cwd, timeout, scratch, persistent)


def leave_plugin_host(env: object) -> SandboxOpening:
    """In the plugin host: the environment a provider created, as it crosses to Hermes. Any other environment
    is cleaned up here and refused, so a sandbox it started does not outlive the refusal."""
    if isinstance(env, SandboxOpening):
        return env
    refusal = ValueError(HOSTED_REFUSAL.format(what=f"The {type(env).__name__} environment"))
    cleanup = getattr(env, "cleanup", None)
    if callable(cleanup):
        try:
            cleanup()
        except Exception as exc:
            raise refusal from exc
    raise refusal


def hosted_shell(opened: object) -> SandboxedShell:
    """The shell Hermes runs for a hosted provider's ``HostSandbox.open``, the sandbox calls going to the host."""
    opening = restore(opened, SandboxOpening)
    if not isinstance(opening, SandboxOpening) or not isinstance(opening.sandbox, HostSandbox):
        raise ValueError(HOSTED_REFUSAL.format(what=f"A {type(opened).__name__} environment"))
    return SandboxedShell(opening.sandbox, opening.cwd, opening.timeout, opening.scratch, opening.persistent)
