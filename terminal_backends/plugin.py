"""Terminal provider adapters for host sandboxes and remote shell transports."""

import logging
import os
import subprocess
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from agent.session_client_env import bound_client_env
from agent.terminal_env_provider import (
    HostLaunch,
    HostSandbox,
    ProcessHandle,
    ScriptBackend,
    ShellBackend,
    ShellScript,
    TerminalEnvironment,
)
from gateway.status import get_process_start_time
from hermes_cli.plugin_host_wire import restore
from hermes_cli.plugin_isolation import HOST_PROCESS_ENV
from hermes_cli.process_identity import own_process_groups, release_process_groups
from terminal_backends.environment import BaseEnvironment, EnvironmentConnectionError
from terminal_backends.environment_foreground import _finish_graceful_pending, _quiet_kill, _quiet_start_graceful
from terminal_backends.environment_output import _popen_bash
from terminal_backends.environment_processes import LongLivedProcessMixin
from terminal_backends.foreground_cleanup import cleanup_active, has_cleanup_owner
from terminal_backends.local import (
    _IS_WINDOWS,
    HostEnvShell,
    LocalEnvironment,
    _force_kill_group_posix,
    _kill_process_group_posix,
    _make_run_env,
    _msys_to_windows_path,
    _start_posix_group_term,
)
from terminal_backends.remote_common import (
    bash_argv,
    exec_group_kill_script,
    launch_remote_kill,
    record_exec_group,
    wait_remote_kills,
)
from terminal_backends.streams import exec_prefix
from tools.context import refuse_after_dropped_question

logger = logging.getLogger(__name__)

HOSTED_REFUSAL = ("{what} cannot cross the plugin host (plugins.isolation: host): only an environment from "
                  "HostSandbox.open or ShellBackend.open can. Set plugins.isolation: in_process to use this backend.")


# How long a cleanup waits for launches, and for service stops, already in progress: either can stall.
_LAUNCH_WAIT_S = 5.0


class _Foreground:
    """One environment's launches, so its cleanup ends every command before the sandbox closes under it."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._running: set[subprocess.Popen] = set()
        self._starting = 0
        self._closing = False

    def refuse_if_closing(self) -> None:
        refuse_after_dropped_question()  # a prefix can ask the user (``ctx.request_approval``)
        if self._closing:
            raise EnvironmentConnectionError("The terminal sandbox is closed")

    def start(self, spawn: Callable[[], subprocess.Popen], kill: Callable[[subprocess.Popen], None], *,
              track: bool = True) -> subprocess.Popen:
        """Run *spawn*, whose process must already carry what *kill* needs: a cleanup that began meanwhile
        *kill*s it here and waits for that. ``track=False`` leaves ending it later to the caller."""
        with self._cond:
            self.refuse_if_closing()
            self._starting += 1
        try:
            proc = spawn()
            with self._cond:
                if track:
                    self._running = {p for p in self._running if p.poll() is None} | {proc}
                late = self._closing
            if late:
                _quiet_kill(kill, proc)
            return proc
        finally:
            with self._cond:
                self._starting -= 1
                self._cond.notify_all()

    def stop(self, env: BaseEnvironment) -> None:
        """Refuse new launches, end the running commands, then wait (bounded) for launches in progress."""
        with self._cond:
            self._closing = True
            running = [p for p in self._running if p.poll() is None]
            self._running.clear()
        started = [_quiet_start_graceful(env, proc) for proc in running]
        _finish_graceful_pending([pending for pending in started if pending is not None])
        with self._cond:
            self._cond.wait_for(lambda: self._starting == 0, timeout=_LAUNCH_WAIT_S)


class SharedClose:
    """The provider's ``close()`` for one shell, or for a retired one and its replacements: they may use the same
    container, so each shell's ``close()`` waits until the last of them is done."""

    def __init__(self) -> None:
        self._lock, self._users, self._due = threading.Lock(), 1, list[Callable[[], None]]()

    def join(self) -> "SharedClose":
        with self._lock:
            self._users += 1
        return self

    def leave_if_last(self) -> "SharedClose | None":
        if self._users > 1:
            return self
        self.leave()
        return None

    def leave(self, close: Callable[[], None] | None = None) -> None:
        with self._lock:
            self._users -= 1
            self._due += [close] if close else []
            due, self._due = (self._due, []) if self._users <= 0 else ([], self._due)
        for number, run in enumerate(due, 1):
            try:
                run()
            except Exception:
                if number == len(due):
                    raise
                logger.warning("Closing a replaced sandbox failed", exc_info=True)


class _GuardedServices(LongLivedProcessMixin):
    """Long-lived processes started through the shell's ``_foreground``, so none starts once cleanup began."""

    _foreground: _Foreground
    _closing: SharedClose | None  # None once this shell is cleaned up
    # _Foreground.stop already waited for starts in progress; one still stalled must not hold up close().
    _long_lived_lock_wait_s = 1.0
    _long_lived_stop_wait_s = _LAUNCH_WAIT_S

    def _close_sandbox(self, close: Callable[[], None]) -> None:
        closing, self._closing = self._closing, None  # cleanup() may run again, from __del__
        if closing is not None:
            closing.leave(close)

    def _check_launch_allowed(self) -> None:
        self._foreground.refuse_if_closing()  # the prefix calls may have outlasted the cleanup's wait

    def _spawn_long_lived(self, argv: list[str], child_env: dict | None) -> subprocess.Popen:
        spawn = super()._spawn_long_lived
        return self._foreground.start(lambda: spawn(argv, child_env), self._reap_long_lived, track=False)


class SandboxedShell(_GuardedServices, LocalEnvironment):
    uses_host_filesystem = False

    def __init__(self, sandbox: HostSandbox, cwd: str, timeout: int, scratch: str, persistent: bool) -> None:
        self._shell_policy = sandbox
        self._sandbox = sandbox
        self._closing = SharedClose()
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
            lambda: run(cmd_string, login=login, timeout=timeout, stdin_data=stdin_data), self._kill_process)

    def _launch_prefix(self, launch: HostLaunch) -> tuple[str, ...]:
        prefix = self._sandbox.prefix(launch)
        if not isinstance(prefix, tuple) or not prefix:
            raise ValueError("Sandbox prefix must be a nonempty tuple of argv words")
        self._foreground.refuse_if_closing()  # the call above may have outlasted the cleanup's wait
        return prefix

    def cleanup(self) -> None:
        try:
            self._foreground.stop(self)
            super().cleanup()
        finally:
            self._close_sandbox(self._sandbox.close)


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


@dataclass(frozen=True, slots=True)
class _Teardown:
    """How to reach the sandbox without asking the plugin, whose host may be slow or gone by then."""

    prefix: list[str]
    client_env: dict[str, str]

    def launch(self, script: str, label: str) -> subprocess.Popen | None:
        """Start *script* in the sandbox and return at once, bounded as :func:`launch_remote_kill` is."""
        try:
            return launch_remote_kill([*self.prefix, *bash_argv(script)], label=label, env=self.client_env)
        except RuntimeError:  # no thread can start any more: the interpreter is exiting
            logger.debug("%s could not be supervised", label, exc_info=True)
            return None


class PrefixedShell(_GuardedServices, HostEnvShell):
    """Bash inside the sandbox a ``ShellBackend``'s argv prefix reaches, spawned here in both isolation modes."""

    def __init__(self, backend: ShellBackend | _CarriedShell, cwd: str, timeout: int, scratch: str,
                 persistent: bool, sudo_probe: bool) -> None:
        self._shell_policy = backend
        self._backend = backend
        self._closing = SharedClose()
        self._foreground = _Foreground()
        self._remote_kills: list[subprocess.Popen] = []
        self._remote_kills_lock = threading.RLock()  # reentrant: an exit signal can kill on the same thread
        self._teardown: _Teardown | None = None  # the latest launch's
        self._client_env: dict[str, str] | None = None
        self._client_env_scoped = False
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

    def _snapshot_script_kwargs(self, cwd: str, snap: str | None = None) -> dict:
        # The host may not be able to read the snapshot, so the shell itself finds other spellings of a key.
        return {**super()._snapshot_script_kwargs(cwd, snap), "declared_keys": self._declared_secret_names()}

    def exec_prefix(self, *, user: str | None = None, interactive: bool = True) -> list[str] | None:
        prefix = self._backend.exec_prefix(user=user, interactive=interactive)
        if prefix is None:
            return None
        if not isinstance(prefix, (tuple, list)) or not prefix:  # a tuple crosses the plugin host as a list
            raise ValueError("exec_prefix must return a nonempty tuple of argv words, or None")
        return [str(word) for word in prefix]

    def client_env(self) -> dict[str, str]:
        """The environment for a stream's client: the calling session's own. A thread that carries no session
        (a port forward's) gets the one the latest session's command got."""
        if self._client_env is None or bound_client_env() is not None:
            return _make_run_env(self.env)
        return self._client_env

    def _run_bash(self, cmd_string: str, *, login: bool = False, timeout: int = 120,
                  stdin_data: str | None = None) -> subprocess.Popen:
        return self._foreground.start(lambda: self._spawn(cmd_string, login, stdin_data), self._kill_process)

    def _spawn(self, cmd_string: str, login: bool, stdin_data: str | None) -> subprocess.Popen:
        """The command's client, returned with everything its kill needs already attached."""
        kill_prefix = self.exec_prefix(interactive=False)
        prefix = kill_prefix if stdin_data is None else self.exec_prefix(interactive=True)
        if prefix is None or kill_prefix is None:
            raise EnvironmentConnectionError("The terminal sandbox is not running")
        pidfile = f"{self._scratch.rstrip('/')}/.hermes-exec-{uuid.uuid4().hex}.pid"
        argv = [*prefix, *bash_argv(record_exec_group(cmd_string, pidfile), login)]
        client_env = _make_run_env(self.env)
        scoped = bound_client_env() is not None
        if scoped or not self._client_env_scoped:
            self._client_env, self._client_env_scoped = client_env, scoped
        self._foreground.refuse_if_closing()  # exec_prefix may have outlasted the cleanup's wait
        # A new session: a prefix that execs in place would otherwise share Hermes' process group,
        # which is the group exec_group_kill_script signals.
        proc = _popen_bash(argv, stdin_data, env=client_env,
                           start_new_session=True)  # detached-spawn: ok — owned via own_process_groups right below
        if not _IS_WINDOWS:
            own_process_groups([proc.pid])
            proc._hermes_pgid = proc.pid  # ty: ignore[unresolved-attribute]  # kill metadata, not a pipe
            proc._hermes_pgid_start = get_process_start_time(proc.pid)  # ty: ignore[unresolved-attribute]
        proc._hermes_exec_pidfile = pidfile  # ty: ignore[unresolved-attribute]
        proc._hermes_teardown = self._teardown = _Teardown(kill_prefix, client_env)  # ty: ignore[unresolved-attribute]
        return proc

    def _spawn_long_lived(self, argv: list[str], child_env: dict | None) -> subprocess.Popen:
        spawn = LongLivedProcessMixin._spawn_long_lived

        def start() -> subprocess.Popen:
            prefix = exec_prefix(self, interactive=False)
            if prefix is None:
                raise NotImplementedError(f"{type(self).__name__} cannot host a long-lived stdio stream")
            teardown = _Teardown(prefix, self.client_env())
            self._foreground.refuse_if_closing()
            proc = spawn(self, argv, child_env)
            proc._hermes_teardown = teardown  # ty: ignore[unresolved-attribute]
            return proc

        return self._foreground.start(start, self._reap_long_lived, track=False)

    def _stop_remote_service(self, proc: subprocess.Popen, scope: Any) -> None:
        """Through the stored prefix: ``execute`` would ask the plugin, and is refused once cleanup began."""
        teardown, pidfile = getattr(proc, "_hermes_teardown", None), getattr(proc, "_hermes_remote_pidfile", None)
        if teardown is None or pidfile is None:
            return
        stopper = teardown.launch(self._service_stop_script(pidfile), "shell-service-stop")
        if stopper is not None:
            wait_remote_kills([stopper])
        if stopper is None or stopper.poll() != 0:
            logger.warning("long-lived service stop command failed for %s", pidfile)

    def _wait_for_process(self, proc: ProcessHandle, *args: Any, **kwargs: Any) -> dict:
        """What a finished command left running in the sandbox is no longer Hermes' to kill."""
        try:
            return super()._wait_for_process(proc, *args, **kwargs)
        finally:
            if not _IS_WINDOWS and isinstance(proc, subprocess.Popen):
                release_process_groups([proc.pid])

    def _kill_in_sandbox(self, proc: ProcessHandle) -> None:
        """Start killing the command inside the sandbox: ending only its local client can leave it running."""
        teardown, pidfile = getattr(proc, "_hermes_teardown", None), getattr(proc, "_hermes_exec_pidfile", None)
        if teardown is None or pidfile is None or not cleanup_active():
            return
        killer = teardown.launch(exec_group_kill_script(pidfile), "shell-exec-kill")
        if killer is not None:
            with self._remote_kills_lock:
                self._remote_kills = [*(p for p in self._remote_kills if p.poll() is None), killer]

    def _start_graceful_kill(self, proc: ProcessHandle) -> Any:
        """TERM the command and its client's group; the token :func:`_finish_graceful_pending` escalates."""
        self._kill_in_sandbox(proc)
        if _IS_WINDOWS:
            super()._kill_process(proc)
            return None
        try:
            return _start_posix_group_term(proc)
        except OSError:
            super()._kill_process(proc)
            return None

    def _kill_process(self, proc: ProcessHandle) -> None:
        if has_cleanup_owner() and not _IS_WINDOWS:
            self._kill_in_sandbox(proc)
            try:
                _kill_process_group_posix(proc)
            except OSError:
                super()._kill_process(proc)
            return
        pending = self._start_graceful_kill(proc)
        if pending is not None:
            _finish_graceful_pending([pending])

    def _force_kill_process(self, proc: ProcessHandle) -> None:
        """No grace or wait: the caller ``os._exit()``s next."""
        self._kill_in_sandbox(proc)
        if _IS_WINDOWS:
            super()._kill_process(proc)
        else:
            _force_kill_group_posix(proc)

    def _remove_snapshots(self) -> None:
        """Delete this session's snapshots, which hold what its commands exported, from the sandbox."""
        if self._teardown is None:  # nothing ever ran
            return
        snap, stem = self._quote_shell_path(self._snapshot_path), self._quote_shell_path(self._snapshot_path[:-3])
        remover = self._teardown.launch(f"rm -f -- {snap} {snap}.tmp.* {stem}-*.sh*", "shell-snapshot-cleanup")
        if remover is not None:
            wait_remote_kills([remover])

    def cleanup(self) -> None:
        try:
            self._foreground.stop(self)
            self.stop_all_processes()
        finally:
            try:
                wait_remote_kills(self._remote_kills)
                self._remove_snapshots()
            finally:
                self._close_sandbox(self._backend.close)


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
