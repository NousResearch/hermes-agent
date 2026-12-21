"""SessionDB write phases: local mutex patience and post-commit maintenance."""
from contextlib import contextmanager
import logging
import sqlite3
import sys
import threading
import time
from collections import deque
from typing import Optional

from persistence.core.context import foreground_write

logger = logging.getLogger("hermes_state")

# One holder line per database per window: under a real stall every queued writer times out at
# once, and N identical lines would bury the one that names the holder.
_OWNER_LOG_INTERVAL_S = 30.0
_owner_log_lock = threading.Lock()
_owner_logged_at: dict[str, float] = {}


class WriterMutexTimeout(sqlite3.OperationalError):
    """The local writer is busy, not a damaged database or a provider failure.

    Carries SQLITE_BUSY so every caller that retries or defers on lock contention
    (``is_sqlite_lock_error``, ``classify_persistence_error`` -> ``"locked"``) treats it the same
    way; the type and the ``in-process`` wording tell it apart from a foreign SQLite writer, which
    surfaces as the ``another Hermes process held the state.db write lock`` error instead."""

    def __init__(self, message: str):
        super().__init__(message)
        self.sqlite_errorcode = sqlite3.SQLITE_BUSY
        self.sqlite_errorname = "SQLITE_BUSY"


class FairFifoLock:
    """Non-reentrant lock that hands ownership to waiters in arrival order, foreground first.

    ``threading.Lock`` wakes an arbitrary waiter and lets a newly arriving thread take the lock
    before the woken one runs. A stream of short writers can therefore keep a transcript write or
    a deadline-bound lease renewal waiting without any single holder being slow. Queues bound that
    wait by the work queued ahead of it. A timed-out waiter leaves its queue, so ownership is never
    handed to a thread that already left.

    Two queues: a ``foreground`` waiter (a write on a person's wait for the first model reply,
    ``persistence.core.context.foreground_write``) is served before every queued background waiter,
    so a turn's setup writes wait for at most the write in progress, never for the backlog other
    sessions' tool loops, subagents and timers queued. Arrival order holds within each queue.

    Each waiter sleeps on its own condition and only the waiter whose turn it is gets woken: waking
    them all on every release costs every queued thread a wakeup and a GIL round per write.
    """

    def __init__(self) -> None:
        self._mutex = threading.Lock()
        self._owner: Optional[int] = None
        self._waiters: tuple[deque, deque] = (deque(), deque())  # (foreground, background)

    def _first_waiter(self) -> Optional[threading.Condition]:
        return next((queue[0] for queue in self._waiters if queue), None)

    def acquire(self, blocking: bool = True, timeout: float = -1, *, foreground: bool = False) -> bool:
        if not blocking and timeout != -1:
            raise ValueError("can't specify a timeout for a non-blocking call")
        me = threading.get_ident()
        with self._mutex:
            # Like threading.Lock, an owner re-acquiring itself never succeeds. Non-blocking calls
            # return at once; a timed call still queues so that it waits out its timeout (and, if
            # another thread releases the lock, gets its turn) instead of raising.
            if self._owner is None and self._first_waiter() is None:
                self._owner = me
                return True
            if not blocking or timeout == 0:
                return False
            ticket, queue = threading.Condition(self._mutex), self._waiters[0 if foreground else 1]
            queue.append(ticket)
            deadline = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            granted = False
            try:
                while self._owner is not None or self._first_waiter() is not ticket:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        return False
                    ticket.wait(remaining)
                granted = True
            finally:
                if not granted:  # timed out or interrupted (KeyboardInterrupt): leave, wake the next waiter
                    queue.remove(ticket)
                    self._wake_next()
            queue.popleft()
            self._owner = me
            return True

    def _wake_next(self) -> None:
        first = self._first_waiter()
        if first is not None and self._owner is None:
            first.notify()

    def release(self) -> None:
        with self._mutex:
            if self._owner is None:
                raise RuntimeError("release unlocked lock")
            self._owner = None
            self._wake_next()

    def locked(self) -> bool:
        with self._mutex:
            return self._owner is not None

    def __enter__(self) -> bool:
        self.acquire()
        return True

    def __exit__(self, *exc_info) -> None:
        self.release()


_WRAPPER_NAMES = frozenset({"_write_sql", "_write_rowcount"})


def write_site(fn):
    """Where this write comes from, as code objects (no frame: locals are never retained): the
    caller of ``_execute_write`` (or of the generic ``_write_sql``/``_write_rowcount`` wrappers)
    and the write callback. Formatted only when a waiter has to name the holder."""
    caller = None
    try:
        frame = sys._getframe(2)  # 0: here, 1: _execute_write, 2: its caller
        if frame.f_code.co_name in _WRAPPER_NAMES and frame.f_back is not None:
            frame = frame.f_back
        caller = frame.f_code
    except ValueError:  # call stack shallower than expected: the callback alone names the write
        frame = None
    finally:
        frame = None
    return caller, getattr(fn, "__code__", None)


_READ_WRAPPER_NAMES = frozenset({"_read_ctx", "_read_ctx_gen", "_read_ctx_with_timeout", "__enter__", "_query_one", "_query_all", "_read_sql", "_read_one", "_read_all", "_read_retrying_ioerr"})


def read_site():
    """Where a writer-lock fallback read comes from, as a ``(caller, None)`` code-object tuple
    (same shape as ``write_site``; no frames retained)."""
    caller = None
    frame = None
    try:
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_name in _READ_WRAPPER_NAMES:
            frame = frame.f_back
        if frame is not None:
            caller = frame.f_code
    except ValueError:
        caller = None
    finally:
        frame = None
    return caller, None


def _describe_code(code) -> str:
    module = (getattr(code, "co_filename", "") or "?").rsplit("/", 1)[-1].removesuffix(".py")
    return f"{module}:{getattr(code, 'co_qualname', None) or getattr(code, 'co_name', '?')}"


def describe_site(site) -> str:
    """``module:qualname`` of the recorded caller (and callback): code locations, never arguments."""
    if not isinstance(site, tuple):
        return "?"
    caller, callback = site
    parts = [_describe_code(code) for code in (caller, callback) if code is not None]
    return " -> ".join(parts) or "?"


@contextmanager
def writer_mutex_until(lock, deadline, *, db=None, site=None):
    """Do not let an observation or lease renewal queue forever behind another writer.

    With ``db``, the holder (thread name, write callback, acquire time) is recorded on
    ``db._writer_owner`` while held, so a refused waiter can name it. Only code locations are
    recorded: no SQL, parameters or frame locals."""
    if not lock.acquire(timeout=max(0.0, deadline - time.monotonic()), foreground=foreground_write()):
        if db is not None:
            _log_writer_owner(db, site)
        raise WriterMutexTimeout(
            "database is locked (in-process state.db writer mutex exceeded write patience)"
        )
    if db is not None:
        db._writer_owner = (threading.current_thread().name, site, time.monotonic())
    try:
        yield
    finally:
        if db is not None:
            db._writer_owner = None
        lock.release()


def _log_writer_owner(db, waiter_site) -> None:
    """One rate-limited WARNING naming who holds the writer mutex a waiter just gave up on."""
    key = str(getattr(db, "db_path", "?"))
    now = time.monotonic()
    with _owner_log_lock:
        if now - _owner_logged_at.get(key, -_OWNER_LOG_INTERVAL_S) < _OWNER_LOG_INTERVAL_S:
            return
        _owner_logged_at[key] = now
    owner = getattr(db, "_writer_owner", None)
    if owner is None:
        holder = "an untracked holder (a read served on the writer connection, a checkpoint or maintenance)"
    else:
        name, site, since = owner
        holder = f"thread {name!r} in {describe_site(site)} (held for {now - since:.1f}s)"
    logger.warning(
        "%s: in-process writer mutex unavailable within write patience for %s on thread %r; held by %s. "
        "Not a foreign SQLite writer; the refused write is retried or deferred by its caller. "
        "Logged at most once per %.0fs per database.",
        getattr(getattr(db, "db_path", None), "name", key), describe_site(waiter_site),
        threading.current_thread().name, holder, _OWNER_LOG_INTERVAL_S,
    )


def maintain_after_commit(db):
    """Count committed writes and run due maintenance after releasing the writer mutex."""
    db._write_count += 1
    if db._write_count % db._CHECKPOINT_EVERY_N_WRITES == 0:
        db._try_wal_checkpoint()
    if db._write_count % db._FTS_MERGE_EVERY_N_WRITES == 0:
        db._try_incremental_merge_fts()
