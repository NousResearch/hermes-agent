"""Platform-independent contract for isolated process execution."""

from __future__ import annotations

from enum import Enum
from typing import Mapping, Protocol, Sequence, runtime_checkable

from hermes_cli.execution_isolation.policy import ExecutionPolicy
from hermes_cli.execution_isolation.result import (
    IsolationFailure,
    IsolationResult,
)


class StreamMode(str, Enum):
    """Supported standard-stream configurations."""

    PIPE = "pipe"
    DEVNULL = "devnull"


class IsolationLaunchError(RuntimeError):
    """Raised when a process cannot be launched with required isolation."""

    def __init__(
        self,
        message: str,
        failures: Sequence[IsolationFailure],
        *,
        backend: str,
    ) -> None:
        super().__init__(message)
        self.backend = backend
        self.failures = tuple(failures)


class ExecutionRequest:
    """Complete input required to launch an isolated process.

    The environment is an explicit mapping, never an instruction to inherit
    the host environment.
    """

    __slots__ = (
        "argv",
        "cwd",
        "environment",
        "policy",
        "stdin",
        "stdout",
        "stderr",
        "stderr_to_stdout",
    )

    def __init__(
        self,
        *,
        argv: Sequence[str],
        cwd: str,
        environment: Mapping[str, str],
        policy: ExecutionPolicy,
        stdin: StreamMode = StreamMode.PIPE,
        stdout: StreamMode = StreamMode.PIPE,
        stderr: StreamMode = StreamMode.PIPE,
        stderr_to_stdout: bool = False,
    ) -> None:
        if isinstance(argv, (str, bytes)) or not argv:
            raise ValueError("argv must be a non-empty sequence of arguments")

        normalized_argv = tuple(argv)
        for argument in normalized_argv:
            if not isinstance(argument, str) or "\x00" in argument:
                raise ValueError("argv contains an invalid argument")

        if not isinstance(cwd, str) or not cwd or "\x00" in cwd:
            raise ValueError("cwd must be a non-empty valid path")

        if not isinstance(environment, Mapping):
            raise TypeError("environment must be an explicit mapping")

        normalized_env: dict[str, str] = {}
        for key, value in environment.items():
            if (
                not isinstance(key, str)
                or not key
                or "=" in key
                or "\x00" in key
            ):
                raise ValueError(f"Invalid environment variable name: {key!r}")

            if not isinstance(value, str) or "\x00" in value:
                raise ValueError(f"Invalid environment value for {key!r}")

            normalized_env[key] = value

        if not isinstance(policy, ExecutionPolicy):
            raise TypeError("policy must be an ExecutionPolicy")

        for name, mode in (
            ("stdin", stdin),
            ("stdout", stdout),
            ("stderr", stderr),
        ):
            if not isinstance(mode, StreamMode):
                raise TypeError(f"{name} must be a StreamMode")

        if not isinstance(stderr_to_stdout, bool):
            raise TypeError("stderr_to_stdout must be a bool")

        if stderr_to_stdout and stderr != StreamMode.PIPE:
            raise ValueError("stderr_to_stdout requires stderr=PIPE")

        self.argv = normalized_argv
        self.cwd = cwd
        self.environment = normalized_env
        self.policy = policy
        self.stdin = stdin
        self.stdout = stdout
        self.stderr = stderr
        self.stderr_to_stdout = stderr_to_stdout


@runtime_checkable
class IsolatedProcess(Protocol):
    """Process interface exposed to Hermes after successful isolation."""

    @property
    def pid(self) -> int:
        """Operating-system process identifier."""
        ...

    @property
    def result(self) -> IsolationResult:
        """Verified isolation result associated with this process."""
        ...

    def poll(self) -> int | None:
        """Return the exit code, or None while the process is running."""
        ...

    def wait(self, timeout: float | None = None) -> int:
        """Wait for process completion."""
        ...

    def terminate(self) -> None:
        """Request process termination."""
        ...

    def kill(self) -> None:
        """Force process termination."""
        ...

    def close(self) -> None:
        """Release process and backend resources."""
        ...


@runtime_checkable
class IsolationBackend(Protocol):
    """Contract implemented by every OS-specific isolation backend."""

    @property
    def name(self) -> str:
        """Backend identifier, such as 'windows' or 'linux'."""
        ...

    def launch(self, request: ExecutionRequest) -> IsolatedProcess:
        """Launch a process inside the requested security boundary.

        Security requirements:

        1. Never execute untrusted code before mandatory restrictions are active.
        2. Never fall back to an ordinary host process.
        3. Raise IsolationLaunchError when required restrictions cannot be applied.
        4. Return only a process whose result reports complete enforcement.
        5. Ensure failed setup terminates any suspended or partially created child.
        """
        ...
