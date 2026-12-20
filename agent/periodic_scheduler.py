"""One process-wide timer thread for periodic maintenance callbacks.

Replaces the per-child ``while not stop.wait(interval): body()`` daemon
threads (delegate heartbeat, durable turn-lease refresher, turn-liveness
watchdog).  With ~130 in-process subagents those added 2-3 sleeping OS
threads per child.  This module keeps ONE daemon thread that only orders due
times; every due body runs on its own short-lived daemon worker.  A blocked
callback therefore cannot delay unrelated lease/liveness timers, while
steady-state thread use stays near zero (workers exist only while a body is
actually running, never one per scheduled handle).

Semantics match the loop they replace: the first call happens ``interval``
seconds after :func:`schedule`, and each following call ``interval`` seconds
after the previous body *returned* (drift-free wrt. body duration was never
a property of the old loops either).  A body that returns ``False`` stops
itself; a body that raises is logged at debug and rescheduled — one bad
callback must never kill the shared thread.  A handle never overlaps itself:
it is re-queued only once its in-flight run has returned.  A worker-start
failure never retires the handle: it is re-queued and logged at warning.
"""

from __future__ import annotations

from contextvars import Context, copy_context
import heapq
import itertools
import logging
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_THREAD_NAME = "hermes-periodic-scheduler"
_CALLBACK_THREAD_PREFIX = "hermes-periodic-callback"


class ScheduledHandle:
    """Cancel token for one scheduled periodic callback."""

    __slots__ = ("_cancelled", "_context", "_fn", "_interval", "_runner", "_runner_started", "_scheduler")

    def __init__(self, scheduler: PeriodicScheduler, fn: Callable[[], object], interval: float):
        self._scheduler = scheduler
        self._fn: Optional[Callable[[], object]] = fn
        self._interval = interval
        self._cancelled = False
        self._runner: Optional[threading.Thread] = None
        self._runner_started: Optional[threading.Event] = None
        # Safe to reuse because this scheduler never overlaps runs of one handle.
        self._context: Optional[Context] = copy_context()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self, wait: Optional[float] = None) -> None:
        """Stop future runs.  ``wait`` (seconds) additionally blocks until an
        in-flight run of this callback finishes — the analogue of
        ``thread.join(timeout=wait)`` on the old per-child thread."""
        self._scheduler._cancel(self, wait)


class PeriodicScheduler:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._heap: list = []  # (due, seq, handle)
        self._seq = itertools.count()
        self._thread: Optional[threading.Thread] = None
        self._starting = False

    def schedule(self, fn: Callable[[], object], interval: float) -> ScheduledHandle:
        handle = ScheduledHandle(self, fn, float(interval))
        thread_to_start: Optional[threading.Thread] = None
        with self._cond:
            self._requeue(handle)
            if (self._thread is None or not self._thread.is_alive()) and not self._starting:
                self._starting = True
                thread_to_start = threading.Thread(target=self._run, name=_THREAD_NAME, daemon=True)
                self._thread = thread_to_start
            self._cond.notify()
        if thread_to_start is not None:
            try:
                thread_to_start.start()
            except Exception:
                retry_thread: Optional[threading.Thread] = None
                with self._cond:
                    self._retire(handle)
                    if self._thread is thread_to_start:
                        self._thread = None
                    if any(not h._cancelled for _, _, h in self._heap):
                        retry_thread = threading.Thread(target=self._run, name=_THREAD_NAME, daemon=True)
                        self._thread = retry_thread
                    else:
                        self._starting = False
                    self._cond.notify_all()
                if retry_thread is not None:
                    try:
                        retry_thread.start()
                    except Exception:
                        logger.warning("failed to start replacement periodic scheduler thread", exc_info=True)
                        with self._cond:
                            if self._thread is retry_thread:
                                self._thread = None
                            self._starting = False
                            self._cond.notify_all()
                    else:
                        with self._cond:
                            self._starting = False
                            self._cond.notify_all()
                raise
            with self._cond:
                self._starting = False
                self._cond.notify_all()
        return handle

    def _cancel(self, handle: ScheduledHandle, wait: Optional[float]) -> None:
        with self._cond:
            self._retire(handle)
            self._cond.notify()
            runner = handle._runner
            started = handle._runner_started
        if wait and runner is not None and threading.current_thread() is not runner:
            deadline = time.monotonic() + wait
            if started is None or started.wait(wait):
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    try:
                        runner.join(remaining)
                    except RuntimeError:
                        pass

    def _prepare_dispatch(self, handle: ScheduledHandle) -> tuple[threading.Thread, threading.Event]:
        """Create ``handle``'s worker under ``_cond`` so ``cancel`` can track it before ``start()``."""
        started = threading.Event()
        runner = threading.Thread(
            target=self._run_callback,
            args=(handle, handle._fn, handle._context),
            name=f"{_CALLBACK_THREAD_PREFIX}-{id(handle):x}",
            daemon=True,
        )
        handle._runner = runner
        handle._runner_started = started
        return runner, started

    def _start_runner(self, handle: ScheduledHandle, runner: threading.Thread, started: threading.Event) -> None:
        """Start ``runner`` outside ``_cond`` so thread startup never holds the scheduler lock."""
        try:
            with self._cond:
                if handle._cancelled:
                    if handle._runner is runner:
                        handle._runner = None
                        handle._runner_started = None
                    return
            runner.start()
        except Exception:
            with self._cond:
                if handle._runner is runner:
                    handle._runner = None
                    handle._runner_started = None
                logger.warning(
                    "failed to start periodic callback worker %r; retrying in %s s",
                    handle._fn,
                    handle._interval,
                    exc_info=True,
                )
                if not handle._cancelled:
                    self._requeue(handle)
                    self._cond.notify()
        finally:
            started.set()

    @staticmethod
    def _retire(handle: ScheduledHandle) -> None:
        """Mark cancelled and drop the callback (``_cond`` held). The callback is usually a bound method of
        the handle's owner, which keeps the handle: an owner -> handle -> method -> owner cycle that outlives
        the turn and, on a quiet gateway, pins the whole agent until a full GC."""
        handle._cancelled = True
        handle._fn = handle._context = None

    def _requeue(self, handle: ScheduledHandle) -> None:
        """Push ``handle``'s next due time (``_cond`` held)."""
        heapq.heappush(self._heap, (time.monotonic() + handle._interval, next(self._seq), handle))

    def _run_callback(self, handle: ScheduledHandle, fn: Callable[[], object], context: Context) -> None:
        stop = False
        try:
            with self._cond:
                if handle._cancelled:
                    return
            stop = context.run(fn) is False
        except Exception:
            logger.debug("periodic callback %r raised", fn, exc_info=True)
        finally:
            with self._cond:
                handle._runner = None
                handle._runner_started = None
                if stop:
                    self._retire(handle)
                elif not handle._cancelled:
                    self._requeue(handle)
                self._cond.notify()

    def _run(self) -> None:
        while True:
            with self._cond:
                while True:
                    if not self._heap:
                        self._cond.wait()
                        continue
                    due, _, handle = self._heap[0]
                    if handle._cancelled:
                        heapq.heappop(self._heap)
                        continue
                    delay = due - time.monotonic()
                    if delay > 0:
                        self._cond.wait(delay)
                        continue
                    heapq.heappop(self._heap)
                    runner, started = self._prepare_dispatch(handle)
                    break
            self._start_runner(handle, runner, started)


_DEFAULT = PeriodicScheduler()


def schedule(fn: Callable[[], object], interval: float) -> ScheduledHandle:
    """Run ``fn()`` every ``interval`` seconds via the shared scheduler."""
    return _DEFAULT.schedule(fn, interval)
