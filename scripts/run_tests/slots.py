"""One slot of the machine-wide worker-slot pool for each pytest process the runner starts.

scripts/run_tests_parallel.py (per file, ``-k`` chunk and retry) and scripts/run_tests_pooled.py
(per pooled batch) take a slot from scripts/worker_slots.py's pool around every pytest process,
the pool vitest runs draw from too. Ctrl-C or any error leaving ``executor`` sets ``STOP``, which
wakes every waiter and cancels queued work; any OSError from the pool turns it off for the rest
of the run with one note, so a broken pool costs the pool, never a test file.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional

# The pool scripts/worker_slots.py keeps for the whole machine, shared with vitest runs:
# (pool dir, size) when this run takes a slot for every pytest process it starts, else None.
# Each local run still starts at most its own share of workers (min(cpus, 8), or -j /
# HERMES_TEST_WORKERS), and every one of them waits for a slot, so concurrent runs (every
# checkout, vitest included) together never run more test processes than the pool has slots.
# No pool on CI (one run owns the runner), on Windows (no flock), or for a runner started
# inside one of our pytest processes (WORKER_SLOT_ENV): that file already holds a slot, and
# waiting for a second one could deadlock.
POOL: Optional[tuple[Path, int]] = None
# Set our children's env; run_tests.sh forwards it, so a nested runner sees it either way.
WORKER_SLOT_ENV = "HERMES_TEST_WORKER_SLOT"
# Set when the run is stopping (Ctrl-C, teardown): wakes every slot waiter, starts nothing new.
STOP = threading.Event()
_slot_wait_noted = threading.Event()
_slot_lock = threading.Lock()


class _RunStopped(BaseException):
    """A slot wait ended because the run is stopping; the file never started. A BaseException,
    so the worker boundaries that record ``Exception`` as a crashed file let it through."""


def open_for_run() -> None:
    """Decide once, at runner start, whether this run draws from the pool (sets ``POOL``)."""
    global POOL
    POOL = _usable_pool()


def _usable_pool() -> Optional[tuple[Path, int]]:
    if os.environ.get("CI") or os.environ.get(WORKER_SLOT_ENV):
        return None
    try:
        from scripts import worker_slots
    except ImportError:  # Windows: no fcntl
        return None
    try:
        pool_dir, size = worker_slots.default_pool_dir(), worker_slots.pool_size()
        worker_slots.check_pool(worker_slots.open_pool(pool_dir), size)
    except OSError as exc:
        _note_pool_unusable(exc)
        return None
    return pool_dir, size


def _note_pool_unusable(exc: OSError) -> None:
    print(f"note: worker-slot pool unavailable ({exc}); running without it", file=sys.stderr, flush=True)


def _acquire(label: str) -> list[int]:
    """One slot for one pytest process, [] when this run has no pool (any pool OSError turns
    the pool off for the rest of the run, with one note). Raises _RunStopped once stopping."""
    global POOL
    if STOP.is_set():
        raise _RunStopped
    slots = POOL
    if slots is None:
        return []
    from scripts import worker_slots
    pool_dir, size = slots
    started = time.monotonic()
    try:
        fds = worker_slots.acquire(pool_dir, size, 1, f"pid {os.getpid()} ({label})", "", None,
                                   report=False, stop=STOP)
    except worker_slots.CallerGone:
        raise _RunStopped from None
    except OSError as exc:
        with _slot_lock:
            if POOL is not None:
                POOL = None
                _note_pool_unusable(exc)
        return []
    waited = time.monotonic() - started
    if waited >= worker_slots.REPORT_SECONDS and not _slot_wait_noted.is_set():
        _slot_wait_noted.set()
        print(f"note: waited {waited:.0f}s for a worker slot; other test runs hold the pool "
              f"({pool_dir}):\n{worker_slots.describe_holders(pool_dir, size)}", flush=True)
    return fds


@contextlib.contextmanager
def worker_slot(label: str):
    """Hold one pool slot for the life of one pytest process (per file, -k chunk, retry or
    pooled batch). A killed runner's slots go back with it: they are flock(2)s on
    non-inheritable fds, released by the kernel when the process exits."""
    fds = _acquire(label)
    try:
        yield
    finally:
        for fd in fds:
            os.close(fd)


@contextlib.contextmanager
def executor(jobs: int):
    """The worker pool both dispatch paths use. Leaving it on an error (Ctrl-C) stops the run:
    queued work is cancelled and every slot waiter wakes, so nothing new starts."""
    pool = ThreadPoolExecutor(max_workers=jobs)
    try:
        yield pool
    except BaseException:
        STOP.set()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)


def unless_stopped(callback):
    """A done-callback that ignores futures the stop cancelled or woke (no result to record)."""
    def run(fut: Future) -> None:
        if fut.cancelled() or (STOP.is_set() and isinstance(fut.exception(), _RunStopped)):
            return
        callback(fut)
    return run
