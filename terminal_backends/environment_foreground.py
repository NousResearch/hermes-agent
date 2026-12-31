"""Process-wide registry and exit-time teardown for in-flight foreground commands.

Every foreground command runs in its own session/process group so a host exiting
mid-command (TUI client gone, SIGTERM, watchdog) would orphan the whole process
tree. ``BaseEnvironment.execute`` enters and leaves the spawn window through the
helpers here, and process-exit funnels call ``kill_live_foreground_processes``.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from terminal_backends.environment import BaseEnvironment
    from terminal_backends.environment_output import ProcessHandle

logger = logging.getLogger(__name__)

# Foreground commands in flight in THIS process, across every environment.
_live_foreground: dict[int, tuple[BaseEnvironment, ProcessHandle]] = {}
# Reentrant, and the hard-exit path only ever takes it with a timeout: a signal handler can run
# on a thread that already holds it.
_live_foreground_cond = threading.Condition(threading.RLock())
_exit_fenced = False  # one-way, set by the hard-exit kill: no foreground command spawns after it
_spawns_in_flight = 0  # past the fence check, child maybe alive, not yet in _live_foreground
_cleanup_epoch = 0  # monotonic counter bumped when each cleanup finishes so late spawns self-kill
_cleanup_waiters = 0  # graceful cleanups currently draining in-flight spawns
_GRACEFUL_SPAWN_WAIT_S = 0.5
_HARD_KILL_BUDGET_S = 0.5


def _enter_foreground_spawn() -> int | None:
    """Enter the in-flight spawn window; returns the current cleanup epoch or None if hard-fenced."""
    global _spawns_in_flight
    with _live_foreground_cond:
        if _exit_fenced:
            return None
        _spawns_in_flight += 1
        return _cleanup_epoch


def _leave_foreground_spawn(env: BaseEnvironment, spawned, entered_epoch: int) -> str:
    """Publish ``spawned`` (None: failed); return kill mode ('force', 'graceful', or '')."""
    global _spawns_in_flight
    with _live_foreground_cond:
        _spawns_in_flight -= 1
        if spawned is not None:
            # Always register before returning either kill mode so a concurrent hard shutdown
            # can still find and force-kill the child while graceful TERM is in progress.
            _live_foreground[id(spawned)] = (env, spawned)
        _live_foreground_cond.notify_all()
        if spawned is None:
            return ""
        if _exit_fenced:
            return "force"
        return "graceful" if _cleanup_epoch > entered_epoch and _cleanup_waiters == 0 else ""


def _unregister_foreground_spawn(spawned) -> None:
    """Remove ``spawned`` from the live foreground registry after its command finishes."""
    with _live_foreground_cond:
        _live_foreground.pop(id(spawned), None)


def _quiet_kill(kill: Callable, proc) -> None:
    try:
        kill(proc)
    except Exception:
        logger.debug("exit-time kill of a foreground command failed", exc_info=True)


def _mark_exit_killed(proc) -> None:
    """Note on a still running ``proc`` that Hermes is about to kill it. The kill lands between two polls of
    ``_wait_for_process``, which then sees only an exit code: without the note the command reads as finished,
    and a resumed child may repeat it. One that already exited keeps its own result."""
    try:
        if proc.poll() is None:
            proc._hermes_exit_killed = True
    except Exception:
        logger.debug("exit-time mark of a foreground command failed", exc_info=True)


def stop_shell_hook_runs(*, fence: bool) -> None:
    """Stop background shell hooks (``async_rewake``); ``fence`` also refuses later starts, for a caller
    about to ``os._exit`` after a graceful sweep. They exist only where their module was loaded: never
    import it on the way out, and never let a failure there cost a foreground kill."""
    rewake = sys.modules.get("agent.shell_hooks.rewake")
    if rewake is None:
        return
    try:
        rewake.stop_all(fence=fence)
    except Exception:  # health: allow BLE001 -- exit sweep: the foreground kill must still run
        logger.warning("exit-time stop of async_rewake shell hooks failed", exc_info=True)


def _quiet_start_graceful(env: BaseEnvironment, proc):
    """Begin graceful termination of ``proc``; returns a batch-wait token or None if finished inline."""
    starter = getattr(env, "_start_graceful_kill", None)
    if starter is not None:
        try:
            return starter(proc)
        except Exception:
            logger.debug("exit-time graceful kill start failed", exc_info=True)
            return None
    _quiet_kill(env._kill_process, proc)
    return None


def _finish_graceful_pending(pending: list) -> None:
    """Wait once across all fanned-out graceful kills and escalate survivors together."""
    by_type: dict[type, list] = {}
    for token in pending:
        by_type.setdefault(type(token), []).append(token)
    for token_cls, tokens in by_type.items():
        try:
            token_cls.finish_batch(tokens)
        except Exception:
            logger.debug("exit-time graceful kill finish failed", exc_info=True)


def _drain_live_foreground(
    killed: dict[int, object],
    signal_fn: Callable[[list[tuple[int, tuple[BaseEnvironment, ProcessHandle]]]], None],
    deadline: float,
    *,
    hard: bool,
) -> None:
    """Drain newly registered foreground handles until spawns clear or ``deadline`` expires."""
    while (remaining := deadline - time.monotonic()) > 0:
        if not (_live_foreground_cond.acquire(timeout=remaining) if hard else _live_foreground_cond.acquire()):
            return
        try:
            pending = [(k, v) for k, v in _live_foreground.items() if k not in killed]
            if not pending:
                if _spawns_in_flight == 0 or (remaining := deadline - time.monotonic()) <= 0:
                    return
                _live_foreground_cond.wait(remaining)
                pending = [(k, v) for k, v in _live_foreground.items() if k not in killed]
        finally:
            _live_foreground_cond.release()
        if pending:
            signal_fn(pending)


def kill_live_foreground_processes(*, now: bool = False) -> int:
    """Kill every in-flight foreground command's process tree; returns how many were signalled.

    On the graceful path (``now=False``), already-known handles are signalled immediately (fanning
    out SIGTERM across all live POSIX process groups without spawning threads), cleanup then waits
    up to ``_GRACEFUL_SPAWN_WAIT_S`` (0.5 s) for in-flight spawns to register, bumps the cleanup
    epoch as it finishes so any spawn that was in flight before or during cleanup self-kills if it
    registers afterward, and finally shares one TERM grace wait + SIGKILL escalation across all
    pending groups. ``now=True`` (before ``os._exit``) raises the one-way exit fence and runs SDK
    cancels on daemon threads (falling back inline if a thread cannot start) under
    ``_HARD_KILL_BUDGET_S`` (skipping a remote cancel rather than blocking the hard-exit caller
    if a thread cannot start)."""
    global _exit_fenced, _cleanup_epoch, _cleanup_waiters
    stop_shell_hook_runs(fence=now)  # background shell hooks lead their own group: killed in both modes
    killed: dict[int, object] = {}
    pending_graceful: list = []
    remote: list[threading.Thread] = []

    def _signal(items: list[tuple[int, tuple[BaseEnvironment, ProcessHandle]]]) -> None:
        for _, (_, proc) in items:  # all before the first kill: cancelling one SDK command can end its whole sandbox
            _mark_exit_killed(proc)
        for key, (env, proc) in items:
            if key in killed:
                continue
            killed[key] = proc
            if not now:
                token = _quiet_start_graceful(env, proc)
                if token is not None:
                    pending_graceful.append(token)
            elif isinstance(proc, subprocess.Popen):  # killpg/kill: never blocks
                _quiet_kill(env._force_kill_process, proc)
            else:
                t = threading.Thread(  # health: allow HX012 -- hard-exit cancel right before os._exit; no profile I/O
                    target=_quiet_kill, args=(env._force_kill_process, proc), daemon=True,
                )
                try:
                    t.start()
                except RuntimeError:
                    # Never run a blocking SDK cancel inline on the hard-exit caller: it would
                    # stall the watchdog past _HARD_KILL_BUDGET_S before os._exit().
                    logger.debug("hard-exit could not start remote cancel thread; skipping", exc_info=True)
                else:
                    remote.append(t)

    if not now:
        with _live_foreground_cond:
            _cleanup_waiters += 1
            live = list(_live_foreground.items())
        try:
            _signal(live)
            _drain_live_foreground(killed, _signal, time.monotonic() + _GRACEFUL_SPAWN_WAIT_S, hard=False)
        finally:
            with _live_foreground_cond:
                tail = [(k, v) for k, v in _live_foreground.items() if k not in killed]
                _cleanup_waiters -= 1
                # Bump on exit so spawns admitted before OR during cleanup self-kill if they register later.
                _cleanup_epoch += 1
            _signal(tail)
            if pending_graceful:
                _finish_graceful_pending(pending_graceful)
        return len(killed)
    deadline = time.monotonic() + _HARD_KILL_BUDGET_S
    _exit_fenced = True
    if _live_foreground_cond.acquire(timeout=_HARD_KILL_BUDGET_S):
        try:
            _cleanup_epoch += 1
            live = list(_live_foreground.items())
        finally:
            _live_foreground_cond.release()
        _signal(live)
        _drain_live_foreground(killed, _signal, deadline, hard=True)
    else:  # the holder is stuck under our signal: a lock-free copy beats hanging the exit
        _signal(list(_live_foreground.items()))
    for t in remote:
        t.join(max(0.0, deadline - time.monotonic()))
    return len(killed)
