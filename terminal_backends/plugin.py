"""Terminal provider adapters for host sandboxes and remote shell transports."""

from pathlib import Path

from agent.terminal_env_provider import HostLaunch, HostSandbox, ProcessHandle, ScriptBackend, ShellScript
from terminal_backends.environment import BaseEnvironment
from terminal_backends.local import LocalEnvironment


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
