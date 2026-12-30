"""One revocable cleanup attempt for each foreground command."""

from __future__ import annotations

import contextvars
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from typing import Callable

logger = logging.getLogger(__name__)


class ForegroundCleanup:
    """The polling loop and the outer backstop share a worker and its deadline.

    The lock protects publication only; never hold it across a backend call, a
    process-table read or a wait. A syscall already entered cannot be recalled.
    Backend code checks retirement after potentially blocking discovery and
    before starting each teardown phase.
    """

    def __init__(self, budget: float) -> None:
        self._budget = budget
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._retired = threading.Event()
        self._deadline: float | None = None

    def remaining(self) -> float:
        if self._retired.is_set() or self._deadline is None:
            return 0.0
        return max(0.0, self._deadline - time.monotonic())

    def retire(self) -> None:
        self._retired.set()

    def run(self, kill: Callable[[], None], *, drain: threading.Thread | None = None) -> None:
        with self._lock:
            if self._retired.is_set():
                return
            if self._deadline is None:
                self._deadline = time.monotonic() + self._budget
                ctx = contextvars.copy_context()
                try:
                    threading.Thread(  # health: allow HX012 -- copy_context above carries the caller's scope
                        target=ctx.run, args=(self._run, kill, drain), name="terminal-cleanup", daemon=True,
                    ).start()
                except RuntimeError:
                    self._done.set()
                    logger.warning("Could not start foreground terminal cleanup", exc_info=True)
        try:
            self._done.wait(self.remaining())
        finally:
            self.retire()

    def _run(self, kill: Callable[[], None], drain: threading.Thread | None) -> None:
        token = _cleanup.set(self)
        try:
            if self.remaining():
                kill()
            if drain is not None:
                drain.join(min(2.0, self.remaining()))
        except Exception:
            logger.debug("Foreground terminal cleanup failed", exc_info=True)
        finally:
            _cleanup.reset(token)
            self._done.set()


_cleanup: contextvars.ContextVar[ForegroundCleanup | None] = contextvars.ContextVar(
    "terminal_foreground_cleanup", default=None)


def cleanup_remaining(default: float) -> float:
    owner = _cleanup.get()
    return default if owner is None else min(default, owner.remaining())


def cleanup_active() -> bool:
    return cleanup_remaining(1.0) > 0


def has_cleanup_owner() -> bool:
    return _cleanup.get() is not None


@contextmanager
def pin_cleanup_child(proc):
    """Non-blocking pin against CPython's concurrent waitpid calls on this child."""
    lock = getattr(proc, "_waitpid_lock", None)
    if lock is None or not lock.acquire(blocking=False):
        yield False
        return
    try:
        yield proc.returncode is None and cleanup_active()
    finally:
        lock.release()


@contextmanager
def pin_foreground_group(proc, pgid: int):
    """Hold the owned leader's PID across TERM and KILL without delaying the caller.

    The bounded caller takes this pin after discovery and keeps it through the
    grace period: the shell can exit before its children. Non-foreground
    callers retain the existing start-time check and teardown behavior.
    """
    if not has_cleanup_owner() or not isinstance(proc, subprocess.Popen):
        yield cleanup_active()
    elif pgid != proc.pid:
        yield False
    else:
        with pin_cleanup_child(proc) as pinned:
            yield pinned


def kill_cleanup_target(proc) -> None:
    """Use a stable kernel identity for native subprocesses on bounded cleanup."""
    if not cleanup_active():
        return
    if has_cleanup_owner() and os.name == "posix" and isinstance(proc, subprocess.Popen):
        with pin_cleanup_child(proc) as pinned:
            if pinned:
                os.kill(proc.pid, signal.SIGKILL)  # windows-footgun: ok — POSIX only
    else:
        proc.kill()


def kill_snapshotted_child(child) -> None:
    """Signal a discovered descendant without retargeting a reused Linux PID."""
    if not cleanup_active():
        return
    if not has_cleanup_owner() or sys.platform != "linux":
        child.kill()
        return
    # Open the stable handle first, then validate it against the snapshot.
    # If the PID is reused after validation, the fd still targets the old child.
    fd = os.pidfd_open(child.pid)
    try:
        if child.is_running() and cleanup_active():
            signal.pidfd_send_signal(fd, signal.SIGKILL)  # windows-footgun: ok — Linux only
    finally:
        os.close(fd)
