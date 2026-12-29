"""Unbounded executor for gateway turn bodies (see ``GatewayRunner._get_executor`` in gateway/run.py)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import logging
import queue
import threading
import time
from contextlib import suppress

logger = logging.getLogger(__name__)

# A parked worker exits after this long without work, so a burst's threads do not outlive it by much.
_IDLE_TIMEOUT_S = 60.0


def drain_workers(workers, drain_timeout: float) -> int:
    """Share one shutdown deadline across all pools; count workers still using session state."""
    deadline = time.monotonic() + max(float(drain_timeout or 0.0), 0.0)
    for worker in workers:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        worker.join(remaining)
    return sum(1 for worker in workers if worker.is_alive())


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class _Worker:
    __slots__ = ("inbox", "parked", "thread")

    def __init__(self) -> None:
        self.thread: threading.Thread | None = None
        self.inbox: queue.SimpleQueue = queue.SimpleQueue()
        # Set under the lock by the worker's first park. The starter registers its thread after
        # start(), outside the lock; a thread that already parked dropped itself and stays out.
        self.parked = False


class _UnboundedThreadExecutor(concurrent.futures.Executor):
    """Every submitted item starts at once on its own thread; no queue, no cap.

    ``ThreadPoolExecutor(max_workers=None)`` is NOT unbounded (it is ``min(32, cpu_count + 4)``),
    which is the same silent queue at a larger number. An item goes to a parked (idle) worker when
    one exists, otherwise to a new thread. Reuse matters because ``submit`` runs on the event loop
    and ``Thread.start()`` waits there until the new thread gets the GIL: with many turns running,
    every submit (the handoff watcher's 2 s idle gates included) froze the loop (#142061). Handing an
    item to a parked worker is a queue put. A worker parked for ``idle_timeout`` exits. With no parked
    worker the item goes to the starter thread, which starts the new worker off the loop (#153063): a
    burst after an idle minute would otherwise pay one GIL wait on the loop per item.

    A reused thread must look fresh to its next item: each item runs in an empty
    ``contextvars.Context`` (what a new thread starts with), and ``reset_reused_thread_state`` drops
    the thread-keyed state a turn leaves behind before the worker parks. A worker whose reset fails
    is retired, never reused.

    ``_threads`` holds the BUSY threads only, as before: ``_stop_pool`` / ``_shutdown_executor`` join
    and count those. A parked worker holds no work; shutdown wakes it to exit.
    """

    def __init__(self, thread_name_prefix: str = "", idle_timeout: float = _IDLE_TIMEOUT_S):
        self._prefix = thread_name_prefix
        self._threads: set = set()
        self._idle: list[_Worker] = []
        self._shutdown = False
        self._lock = threading.Lock()
        self._n = 0
        self._idle_timeout = idle_timeout
        self._to_start: queue.SimpleQueue = queue.SimpleQueue()
        self._cancel_queued = False  # shutdown(cancel_futures=True): drop items not started yet
        # Started here, once per executor, so no loop-side submit starts a thread.
        # health: allow HX012 -- the starter only starts workers; each item runs in a fresh empty Context
        self._starter = threading.Thread(target=self._start_workers, name=f"{thread_name_prefix}_starter", daemon=True)
        self._starter.start()

    def submit(self, fn, /, *args, **kwargs):
        fut: concurrent.futures.Future = concurrent.futures.Future()
        item = (fut, fn, args, kwargs)
        on_loop = _on_event_loop()
        # One critical section for check + hand-off/start + register (as ThreadPoolExecutor.submit does), so a
        # concurrent shutdown() either refuses this item or sees its thread; never a live, uncounted one.
        with self._lock:
            if self._shutdown:
                raise RuntimeError("cannot schedule new futures after shutdown")
            if self._idle:
                worker = self._idle.pop()  # LIFO: the warmest thread; the coldest time out
                self._threads.add(worker.thread)
                worker.inbox.put(item)
            elif on_loop:
                # The starter takes the GIL wait; shutdown drains it before reading _threads.
                self._to_start.put(item)
            else:
                # Off the loop the wait costs no one else, and a caller sees the OS thread limit here.
                # Start BEFORE registering: an unstarted thread left in _threads would make shutdown's
                # join() raise and skip the quiesce decision.
                self._threads.add(self._new_worker(item)[1])
        return fut

    def _new_worker(self, item, *, start: bool = True) -> tuple[_Worker, threading.Thread]:
        self._n += 1  # callers hold self._lock
        worker = _Worker()
        # The first item goes through the inbox like every later one, never as a thread argument:
        # Thread keeps its args until the thread exits, so a parked worker would pin it (and the turn's
        # agent) until it idled out, or forever on a gateway that keeps it busy.
        worker.inbox.put(item)
        # health: allow HX012 -- a worker serves many items; each runs in a fresh empty Context, as a new thread would
        t = threading.Thread(target=self._work, args=(worker,), name=f"{self._prefix}_{self._n}", daemon=True)
        worker.thread = t
        if start:
            t.start()
        return worker, t

    def _start_workers(self) -> None:
        """Start a worker for each item a loop-side submit queued, until shutdown's sentinel.

        start() runs OUTSIDE the lock: it is the GIL wait the loop must not share. An item cancelled
        while queued (its awaiter went away, or ``shutdown(cancel_futures=True)``) starts nothing."""
        while (item := self._to_start.get()) is not None:
            fut = item[0]
            with self._lock:
                if self._cancel_queued:
                    fut.cancel()
                worker, t = (None, None) if fut.cancelled() else self._new_worker(item, start=False)
            del item
            if t is None:
                continue
            try:
                t.start()
            except RuntimeError as exc:  # the OS thread limit: the awaiting caller gets it, as submit raised it
                with suppress(concurrent.futures.InvalidStateError):  # cancelled meanwhile: nobody waits
                    fut.set_exception(exc)
                continue
            finally:
                del fut
            with self._lock:
                if not worker.parked:
                    self._threads.add(t)

    def _work(self, worker: _Worker) -> None:
        item = worker.inbox.get()  # the first item, queued before start()
        while item is not None:
            fut, fn, args, kwargs = item
            del item
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(contextvars.Context().run(fn, *args, **kwargs))
                except BaseException as exc:  # health: allow BLE001 -- delivered to the item's future, as ThreadPoolExecutor does
                    fut.set_exception(exc)
            del fut, fn, args, kwargs  # a parked worker must not pin the last item's arguments
            item = self._park(worker)

    def _park(self, worker: _Worker):
        """Reset this thread, then wait for its next item; None means exit."""
        from gateway.turn_thread_reset import reset_reused_thread_state

        try:
            reset_reused_thread_state()
            reusable = True
        except Exception:
            logger.warning("turn worker state reset failed; retiring the thread", exc_info=True)
            reusable = False
        # Taking the lock also waits for a submit() starting this thread to finish registering it.
        with self._lock:
            worker.parked = True
            self._threads.discard(worker.thread)
            if self._shutdown or not reusable:
                return None
            self._idle.append(worker)
        try:
            return worker.inbox.get(timeout=self._idle_timeout)
        except queue.Empty:
            with self._lock:
                if worker in self._idle:
                    self._idle.remove(worker)
                    return None
            # submit() claimed this worker as the timeout fired: its item is already on the way.
            return worker.inbox.get()

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False):
        # Nothing waits for a worker. Items the starter has not started yet were accepted: they run,
        # unless cancel_futures drops them, as ThreadPoolExecutor drops its queued work. Either way the
        # starter is done before _threads is read, so callers reading it after shutdown(wait=False)
        # (GatewayRunner._stop_pool) see every item that will run.
        with self._lock:
            self._shutdown = True
            self._cancel_queued = cancel_futures
            idle, self._idle = self._idle, []
        self._to_start.put(None)
        self._starter.join()
        with self._lock:
            threads = list(self._threads)
        for worker in idle:
            worker.inbox.put(None)
        if wait:
            for t in threads:
                t.join()
