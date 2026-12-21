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
    wait by the work queued ahead of it.

    Two queues: a ``foreground`` waiter (a write on a person's wait for the first model reply,
    ``persistence.core.context.foreground_write``) goes ahead of queued background waiters, so a
    turn's setup writes do not wait for the backlog other sessions' tool loops, subagents and timers
    queued. Arrival order holds within each queue. Foreground cannot starve background: after
    ``FOREGROUND_RUN`` consecutive foreground grants while a background waiter is queued, the oldest
    background waiter is next.

    One rule decides every grant, in one step under the mutex: the lock is free, the ticket is next,
    and its deadline has not passed; a ticket past its deadline leaves instead and wakes the next.
    The mutex is only ever held for those short steps, never across a sleep: each waiter sleeps on
    its own gate (a lock the next-in-line's waker opens) and takes the mutex afresh for every check.
    A ticket's whole life (enqueue, sleeps, checks, grant) sits inside one guard, so a waiter leaving
    any other way (an exception such as KeyboardInterrupt at any point) takes the mutex, leaves its
    queue, gives back a grant that never reached its caller, and wakes the next waiter. A wakeup an
    interrupt still loses (one landing inside ``release`` between freeing and waking) costs at most
    ``_SLICE``: a sleeping waiter rechecks that often.
    """

    FOREGROUND_RUN = 4
    _SLICE = 0.25

    def __init__(self) -> None:
        self._mutex = threading.Lock()
        self._owner: Optional[int] = None  # the holder's thread
        self._grant: Optional[object] = None  # the ticket the holder took it with (None: uncontended)
        self._waiters: tuple[deque, deque] = (deque(), deque())  # (foreground, background)
        self._foreground_run = 0  # consecutive foreground grants while a background waiter was queued

    def _next(self) -> Optional[threading.Lock]:
        foreground, background = self._waiters
        if background and (not foreground or self._foreground_run >= self.FOREGROUND_RUN):
            return background[0]
        return foreground[0] if foreground else None

    def _wake_next(self) -> None:
        if self._owner is None and (gate := self._next()) is not None and gate.locked():
            gate.release()

    def _leave(self, queue: deque, ticket: Optional[threading.Lock]) -> None:
        if ticket is not None:
            if ticket in queue:
                queue.remove(ticket)
            elif self._grant is ticket:  # granted, but the grant never reached the caller
                self._owner = self._grant = None
        self._wake_next()

    def _take(self, queue: deque, ticket: threading.Lock, foreground: bool, deadline: Optional[float]):
        """Under the mutex: True when granted, False when past the deadline (left), None to sleep."""
        if deadline is not None and time.monotonic() >= deadline:
            self._leave(queue, ticket)
            return False
        if self._owner is None and self._next() is ticket:
            queue.popleft()
            self._foreground_run = self._foreground_run + 1 if foreground and self._waiters[1] else 0
            self._grant, self._owner = ticket, threading.get_ident()
            return True
        return None

    def acquire(self, blocking: bool = True, timeout: float = -1, *, foreground: bool = False) -> bool:
        if not blocking and timeout != -1:
            raise ValueError("can't specify a timeout for a non-blocking call")
        with self._mutex:
            # Like threading.Lock, an owner re-acquiring itself never succeeds. Non-blocking calls
            # return at once; a timed call still queues so that it waits out its timeout (and, if
            # another thread releases the lock, gets its turn) instead of raising.
            if self._owner is None and not any(self._waiters):
                self._owner, self._grant, self._foreground_run = threading.get_ident(), None, 0
                return True
            if not blocking or timeout == 0:
                return False
            deadline = None if timeout is None or timeout < 0 else time.monotonic() + timeout
        queue, ticket = self._waiters[0 if foreground else 1], None
        try:
            ticket = threading.Lock()
            ticket.acquire()  # the gate starts closed
            with self._mutex:
                queue.append(ticket)
            while True:
                with self._mutex:
                    taken = self._take(queue, ticket, foreground, deadline)
                if taken is not None:
                    return taken
                nap = self._SLICE if deadline is None else min(self._SLICE, deadline - time.monotonic())
                ticket.acquire(True, max(nap, 0.0))
        except BaseException:
            with self._mutex:
                self._leave(queue, ticket)
            raise

    def release(self) -> None:
        with self._mutex:
            if self._owner is None:
                raise RuntimeError("release unlocked lock")
            try:
                self._owner = self._grant = None
            finally:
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
def writer_read_lock(lock: FairFifoLock):
    """Prioritize first-reply reads without promoting checkpoints, recovery or close."""
    lock.acquire(foreground=foreground_write())
    try:
        yield
    finally:
        lock.release()


_WAL_BEGIN_SLICE_MS = 25


def _rollback_writer(conn: sqlite3.Connection) -> None:
    """Release the write slot even if guarded retirement keeps the handle open."""
    try:
        if conn.in_transaction:
            conn.rollback()
    except sqlite3.Error:
        logger.warning("Failed to roll back state.db writer", exc_info=True)


class WriteAttempt:
    """Only a busy sliced BEGIN warrants a short retry, not reopen, SQL or COMMIT."""

    sliced_begin = False

    @contextmanager
    def transaction(self, holder, conn: sqlite3.Connection, deadline: float):
        """The caller holds the writer mutex, including during cleanup."""
        # A previous owner may have quarantined the writer while we queued.
        holder._raise_if_db_corrupt()
        try:
            self.begin(holder, conn, deadline)
            yield
            conn.commit()
        except BaseException:
            # Leave classification to the caller. Closing here could checkpoint
            # damaged WAL frames before a structural error quarantines the writer.
            if holder._conn is conn:
                _rollback_writer(conn)
            raise

    def begin(self, holder, conn: sqlite3.Connection, deadline: float) -> None:
        if not holder._wal_active:
            conn.execute("BEGIN IMMEDIATE")
            return
        previous = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        wait_ms = min(_WAL_BEGIN_SLICE_MS, max(0, int((deadline - time.monotonic()) * 1000)))
        if previous <= wait_ms:
            conn.execute("BEGIN IMMEDIATE")
            return
        failure = None
        try:
            conn.execute(f"PRAGMA busy_timeout={wait_ms}")
            self.sliced_begin = True
            conn.execute("BEGIN IMMEDIATE")
            self.sliced_begin = False
        except BaseException as exc:
            failure = exc
            raise
        finally:
            try:
                conn.execute(f"PRAGMA busy_timeout={previous}")
            except BaseException as restore_error:
                # Neither error may trigger a checkpoint before quarantine. This
                # runs under the writer mutex, so check replacement without reacquiring.
                try:
                    try:
                        _rollback_writer(conn)
                    finally:
                        for error in (failure, restore_error):
                            if isinstance(error, sqlite3.DatabaseError) and holder._is_structural_corruption_error(error):
                                holder._raise_if_db_replaced()
                                holder._halt_db_corrupt(error)
                        holder._close_writer_locked()
                except Exception as cleanup_error:
                    for error in (restore_error, failure):
                        if isinstance(error, (KeyboardInterrupt, SystemExit)):
                            raise error from cleanup_error
                    raise
                if failure is None or not isinstance(restore_error, sqlite3.Error):
                    raise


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
