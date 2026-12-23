"""Terminal provider adapters for host sandboxes and remote shell transports."""

import os
import subprocess
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from agent.terminal_env_provider import (
    HostLaunch,
    HostSandbox,
    ProcessHandle,
    ScriptBackend,
    ShellBackend,
    ShellScript,
    TerminalEnvironment,
)
from hermes_cli.plugin_host_wire import restore
from hermes_cli.plugin_isolation import HOST_PROCESS_ENV
from hermes_cli.process_identity import own_process_groups, release_process_groups
from terminal_backends.environment import BaseEnvironment, EnvironmentConnectionError
from terminal_backends.environment_foreground import _finish_graceful_pending, _quiet_kill, _quiet_start_graceful
from terminal_backends.environment_output import _popen_bash
from terminal_backends.local import _IS_WINDOWS, LocalEnvironment, _make_run_env, _msys_to_windows_path
from terminal_backends.remote_common import (
    bash_argv,
    exec_group_kill_script,
    launch_remote_kill,
    record_exec_group,
    wait_remote_kills,
)

HOSTED_REFUSAL = ("{what} cannot cross the plugin host (plugins.isolation: host): only an environment from "
                  "HostSandbox.open or ShellBackend.open can. Set plugins.isolation: in_process to use this backend.")


class _Foreground:
    """One environment's running commands, so its cleanup ends them before the sandbox closes under them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: set[subprocess.Popen] = set()
        self._stops = 0

    def start(self, env: BaseEnvironment, spawn: Callable[[], subprocess.Popen]) -> subprocess.Popen:
        stops = self._stops
        proc = spawn()
        with self._lock:
            self._running = {p for p in self._running if p.poll() is None} | {proc}
            stopped_meanwhile = self._stops != stops
        if stopped_meanwhile:
            _quiet_kill(env._kill_process, proc)
        return proc

    def stop(self, env: BaseEnvironment) -> None:
        with self._lock:
            self._stops += 1
            running = [p for p in self._running if p.poll() is None]
            self._running.clear()
        started = [_quiet_start_graceful(env, proc) for proc in running]
        _finish_graceful_pending([pending for pending in started if pending is not None])


class SandboxedShell(LocalEnvironment):
    uses_host_filesystem = False

    def __init__(self, sandbox: HostSandbox, cwd: str, timeout: int, scratch: str, persistent: bool) -> None:
        self._shell_policy = sandbox
        self._sandbox = sandbox
        self._foreground = _Foreground()
        self._initial_cwd = ""
        # Read by ProcessRegistry.spawn_via_env, the one place a background launch starts.
        self.background_refusal = "" if sandbox.supports_background else str(sandbox.background_refusal)
        if not Path(scratch).is_absolute() or not Path(scratch).is_dir():
            raise ValueError("Host sandbox scratch must be an existing absolute directory")
        self._scratch = scratch
        super().__init__(cwd, timeout, persistent=persistent)

    def init_session(self) -> None:
        self._initial_cwd = self.cwd  # resolved by LocalEnvironment, not yet moved by the login shell
        super().init_session()

    def get_temp_dir(self) -> str:
        return self._scratch

    def execute(self, command: str, cwd: str = "", **kwargs: Any) -> dict:
        """A relative *cwd* names a directory under the session's own. The shell may start elsewhere
        (``_spawn_cwd``), where the wrapper's ``cd`` would find a different one of the same name."""
        if cwd and not cwd.startswith("~") and not os.path.isabs(_msys_to_windows_path(cwd)):
            cwd = os.path.join(self.cwd, cwd)
        return super().execute(command, cwd, **kwargs)

    def _visible_cwd(self, cwd: str) -> str:
        """*cwd*, unless the sandbox refuses it: then the initial directory, or scratch when that is gone."""
        if cwd == self._initial_cwd or self._sandbox.accept_cwd(cwd):
            return cwd
        return self._initial_cwd if os.path.isdir(self._initial_cwd) else self._scratch

    def _spawn_cwd(self) -> str:
        return self._visible_cwd(super()._spawn_cwd())

    def _usable_cwd(self, cwd: str) -> tuple[str, dict | None]:
        # An explicit directory that exists is the caller's choice. Only the session's own, or a parent
        # swapped in for a missing one, may be moved.
        used, fallback = super()._usable_cwd(cwd)
        if fallback is None and cwd != self.cwd:
            return used, None
        visible = self._visible_cwd(used)
        return (used, fallback) if visible == used else (visible, {"requested": cwd, "used": visible})

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120,
                  stdin_data: str | None = None) -> subprocess.Popen:
        run = super()._run_bash
        return self._foreground.start(
            self, lambda: run(cmd_string, login=login, timeout=timeout, stdin_data=stdin_data))

    def _launch_prefix(self, launch: HostLaunch) -> tuple[str, ...]:
        prefix = self._sandbox.prefix(launch)
        if not isinstance(prefix, tuple) or not prefix:
            raise ValueError("Sandbox prefix must be a nonempty tuple of argv words")
        return prefix

    def cleanup(self) -> None:
        try:
            self._foreground.stop(self)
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


class _CarriedShell(HostSandbox):
    """A ``ShellBackend`` leaving the plugin host, whose wire returns only ``HostSandbox`` objects."""

    def __init__(self, backend: ShellBackend) -> None:
        self._backend = backend

    def prefix(self, launch: HostLaunch) -> tuple[str, ...]:
        raise NotImplementedError("A ShellBackend is opened as a PrefixedShell")

    def exec_prefix(self, *, user: str | None = None, interactive: bool = True) -> tuple[str, ...] | None:
        return self._backend.exec_prefix(user=user, interactive=interactive)

    def prepare(self, command: str, cwd: str) -> str:
        return self._backend.prepare(command, cwd)

    def accept_cwd(self, cwd: str) -> bool:
        return self._backend.accept_cwd(cwd)

    def close(self) -> None:
        self._backend.close()


class PrefixedShell(BaseEnvironment):
    """Bash inside the sandbox a ``ShellBackend``'s argv prefix reaches, spawned here in both isolation modes."""

    # _make_run_env resolves allowlisted values through the active profile, so they stay out of the snapshot.
    _profile_scoped_passthrough = True

    def __init__(self, backend: ShellBackend | _CarriedShell, cwd: str, timeout: int, scratch: str,
                 persistent: bool, sudo_probe: bool) -> None:
        self._shell_policy = backend
        self._backend = backend
        self._foreground = _Foreground()
        self._remote_kills: list[subprocess.Popen] = []
        self._client_env: dict[str, str] | None = None
        self._passwordless_sudo_probe_supported = sudo_probe
        if not scratch:
            raise ValueError("A backend scratch directory is required")
        self._scratch = scratch
        super().__init__(cwd, timeout, persist_env=persistent)
        if self.exec_prefix() is None:  # init_session would only log it, and the first command would retry
            raise EnvironmentConnectionError("The terminal sandbox is not running")
        self.init_session()

    def get_temp_dir(self) -> str:
        return self._scratch

    def exec_prefix(self, *, user: str | None = None, interactive: bool = True) -> list[str] | None:
        prefix = self._backend.exec_prefix(user=user, interactive=interactive)
        if prefix is None:
            return None
        if not isinstance(prefix, (tuple, list)) or not prefix:  # a tuple crosses the plugin host as a list
            raise ValueError("exec_prefix must return a nonempty tuple of argv words, or None")
        return [str(word) for word in prefix]

    def client_env(self) -> dict[str, str] | None:
        """The environment the latest command's client got, for a stream's client: the thread that opens one
        need not carry the session's PATH or profile."""
        return self._client_env

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120,
                  stdin_data: str | None = None) -> subprocess.Popen:
        prefix = self.exec_prefix(interactive=stdin_data is not None)
        if prefix is None:
            raise EnvironmentConnectionError("The terminal sandbox is not running")
        pidfile = f"{self._scratch.rstrip('/')}/.hermes-exec-{uuid.uuid4().hex}.pid"
        argv = [*prefix, *bash_argv(record_exec_group(cmd_string, pidfile), login)]
        client_env = self._client_env = _make_run_env(self.env)
        # A new session: a prefix that execs in place would otherwise share Hermes' process group,
        # which is the group exec_group_kill_script signals.
        proc = self._foreground.start(
            self, lambda: _popen_bash(
                argv, stdin_data, env=client_env,
                start_new_session=True))  # detached-spawn: ok — owned via own_process_groups right below
        if not _IS_WINDOWS:
            own_process_groups([proc.pid])
        proc._hermes_exec_pidfile = pidfile  # ty: ignore[unresolved-attribute]  # kill metadata, not a pipe
        proc._hermes_client_env = client_env  # ty: ignore[unresolved-attribute]  # its kill needs the same client
        return proc

    def _wait_for_process(self, proc: ProcessHandle, *args: Any, **kwargs: Any) -> dict:
        """What a finished command left running in the sandbox is no longer Hermes' to kill."""
        try:
            return super()._wait_for_process(proc, *args, **kwargs)
        finally:
            if not _IS_WINDOWS and isinstance(proc, subprocess.Popen):
                release_process_groups([proc.pid])

    def _kill_process(self, proc: ProcessHandle) -> None:
        """Kill the command inside the sandbox, then its local client: ending only the client can leave it running."""
        pidfile = str(getattr(proc, "_hermes_exec_pidfile", ""))
        try:
            prefix = self.exec_prefix(interactive=False) if pidfile else None
            if prefix:
                killer = launch_remote_kill([*prefix, *bash_argv(exec_group_kill_script(pidfile))],
                                            label="shell-exec-kill", env=getattr(proc, "_hermes_client_env", None))
                self._remote_kills = [*(p for p in self._remote_kills if p.poll() is None), *([killer] if killer else [])]
        finally:
            super()._kill_process(proc)

    def cleanup(self) -> None:
        try:
            self._foreground.stop(self)
            self.stop_all_processes()
            wait_remote_kills(self._remote_kills)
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


@dataclass(frozen=True, slots=True)
class ShellOpening:
    """``ShellBackend.open`` inside the plugin host. Its field names tell it from a ``SandboxOpening`` on the wire."""

    backend: HostSandbox
    cwd: str
    timeout: int
    scratch: str
    persistent: bool
    sudo_probe: bool

    def execute(self, *args: object, **kwargs: object) -> dict[str, object]:
        raise RuntimeError("This shell starts in Hermes: return the opened environment from create_environment")

    def get_temp_dir(self) -> str:
        return self.scratch

    def cleanup(self) -> None:
        self.backend.close()


def _in_plugin_host() -> bool:
    return os.environ.get(HOST_PROCESS_ENV) == "1"


def open_sandbox(sandbox: HostSandbox, cwd: str, timeout: int, scratch: str, persistent: bool) -> TerminalEnvironment:
    if _in_plugin_host():
        return SandboxOpening(sandbox, cwd, timeout, scratch, persistent)
    return SandboxedShell(sandbox, cwd, timeout, scratch, persistent)


def open_shell(backend: ShellBackend, cwd: str, timeout: int, scratch: str, persistent: bool) -> TerminalEnvironment:
    sudo_probe = bool(backend.passwordless_sudo_probe)
    if _in_plugin_host():
        return ShellOpening(_CarriedShell(backend), cwd, timeout, scratch, persistent, sudo_probe)
    return PrefixedShell(backend, cwd, timeout, scratch, persistent, sudo_probe)


def open_transport(backend: ScriptBackend, cwd: str, timeout: int, scratch: str,
                   persistent: bool) -> TerminalEnvironment:
    if _in_plugin_host():
        raise ValueError(HOSTED_REFUSAL.format(what=f"ScriptBackend {type(backend).__name__}, whose process "
                                                    "handles stream from the plugin host,"))
    return TransportShell(backend, cwd, timeout, scratch, persistent)


def leave_plugin_host(env: object) -> SandboxOpening | ShellOpening:
    """In the plugin host: the environment a provider created, as it crosses to Hermes. Any other environment
    is cleaned up here and refused, so a sandbox it started does not outlive the refusal."""
    if isinstance(env, (SandboxOpening, ShellOpening)):
        return env
    refusal = ValueError(HOSTED_REFUSAL.format(what=f"The {type(env).__name__} environment"))
    cleanup = getattr(env, "cleanup", None)
    if callable(cleanup):
        try:
            cleanup()
        except Exception as exc:
            raise refusal from exc
    raise refusal


def hosted_shell(opened: object) -> SandboxedShell | PrefixedShell:
    """The shell Hermes runs for a hosted provider's opened sandbox, the sandbox calls going to the host."""
    opening = restore(opened, SandboxOpening | ShellOpening)
    if isinstance(opening, ShellOpening) and isinstance(opening.backend, HostSandbox):
        return PrefixedShell(cast(_CarriedShell, opening.backend), opening.cwd, opening.timeout, opening.scratch,
                             opening.persistent, opening.sudo_probe)
    if not isinstance(opening, SandboxOpening) or not isinstance(opening.sandbox, HostSandbox):
        raise ValueError(HOSTED_REFUSAL.format(what=f"A {type(opened).__name__} environment"))
    return SandboxedShell(opening.sandbox, opening.cwd, opening.timeout, opening.scratch, opening.persistent)
