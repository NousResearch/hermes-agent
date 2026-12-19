"""What one thread's reads through a ``StoreHolder`` are bound to: the open read snapshot and the read deadline."""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, suppress
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from persistence.sqlite._holder import StoreHolder

# SQLite VM steps between two looks at the clock while a read deadline is set.
_PROGRESS_OPS = 1000


@contextmanager
def interrupted_at(conn: sqlite3.Connection, deadline: float) -> Generator[None, None, None]:
    """A statement still running on *conn* at *deadline* raises ``OperationalError("interrupted")``."""
    conn.set_progress_handler(lambda: 1 if time.monotonic() >= deadline else 0, _PROGRESS_OPS)
    try:
        yield
    finally:
        conn.set_progress_handler(None, 0)


class ReadPins(threading.local):
    """Per thread: ``conn``, the connection an open snapshot holds; ``whole``, whether its reads must not outlive
    that snapshot's transaction; ``deadline``, the ``time.monotonic()`` its reads end at."""

    conn: Optional[sqlite3.Connection] = None
    whole: bool = False
    deadline: Optional[float] = None
    _deadline_conn: Optional[sqlite3.Connection] = None

    def reads_only(self) -> bool:
        """Whether this thread's reads must not write on the way: inside a pinned snapshot, which cannot see the
        write (and may hold the writer mutex it needs), or under a deadline, which a write outlasts."""
        return self.conn is not None or self.deadline is not None

    def wait_before_deadline(self, wait_s: float) -> float:
        """*wait_s*, or what is left before the deadline when that is less."""
        return wait_s if self.deadline is None else min(wait_s, max(0.0, self.deadline - time.monotonic()))

    @contextmanager
    def pinned(self, conn: sqlite3.Connection, *, whole: bool = False) -> Generator[None, None, None]:
        """One read transaction on *conn*, which every read this thread makes inside the block uses."""
        began = not conn.in_transaction
        if began:
            conn.execute("BEGIN")
        self.conn, self.whole = conn, whole
        try:
            yield
        finally:
            self.conn, self.whole = None, False
            if began and conn.in_transaction:
                conn.execute("ROLLBACK")

    @contextmanager
    def under_deadline(
        self, ctx: AbstractContextManager[Optional[sqlite3.Connection]],
    ) -> Generator[Optional[sqlite3.Connection], None, None]:
        """*ctx*'s connection with the deadline installed as its progress handler and the end of its busy wait; a
        nested read on the connection that already carries it leaves both to the outer one."""
        with ctx as conn:
            deadline = self.deadline
            if conn is None or deadline is None or self._deadline_conn is conn:
                yield conn
                return
            previous_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
            conn.execute(f"PRAGMA busy_timeout={math.ceil(self.wait_before_deadline(previous_ms / 1000) * 1000)}")
            self._deadline_conn = conn
            try:
                with interrupted_at(conn, deadline):
                    yield conn
            finally:
                self._deadline_conn = None
                with suppress(sqlite3.Error):
                    conn.execute(f"PRAGMA busy_timeout={int(previous_ms)}")


@contextmanager
def read_deadline(holder: StoreHolder, deadline: float) -> Generator[None, None, None]:
    """Every read this thread makes through *holder* inside the block ends once ``time.monotonic()`` passes
    *deadline*: SQLite raises ``OperationalError("interrupted")`` from the statement then running, and the waits for
    a pooled reader, for the holder's own connection and for a busy store stop there. Nothing in the block writes
    (``ReadPins.reads_only``). Open it before a snapshot, so the pinned connection carries it too."""
    pins = holder._snapshot_pins
    previous, pins.deadline = pins.deadline, deadline
    try:
        yield
    finally:
        pins.deadline = previous


@contextmanager
def whole_read_transaction(holder: StoreHolder) -> Generator[None, None, None]:
    """``transcript_read_snapshot`` for a read that decides from one statement whether to run the next: every read
    inside sees ONE generation on every store, or raises. Without a pooled reader it holds *holder*'s own
    connection, and so the writer mutex, for the block; keep the block to one verb's reads. Inside an open snapshot
    it is that snapshot."""
    pins = holder._snapshot_pins
    if pins.conn is not None:
        yield
        return
    with holder._read_ctx() as conn, pins.pinned(conn, whole=True):
        yield
