"""Test-only statement counting for the sqlite-v2 holder: the connection factory the holder's ``_lend_factory`` seam
takes, and the statement observers the budget and registration gates hook in.

``install()`` sets the seam (``conftest.py`` does at import, so every test of this directory runs with it; a bench or
plugin outside it calls ``install()`` itself). Installed, a write transaction lends a ``TrackedConnection`` over the
holder's writer connection, and a read lends one while a statement observer is attached (with none, the raw pooled
reader, as production lends it). ``TrackedConnection.execute``/``executemany`` report each counted statement
(``is_counted``) to the observers as ``fn(holder, sql, many)``, before running it: one ``executemany`` reports once
with its unexpanded text. Statements the holder runs itself (bootstrap, the store id read, checkpoints) never pass
through it. Its cursors and its error marking are what production lent before the counting left it.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from persistence.sqlite_v2 import _holder
from persistence.sqlite_v2._holder import _FED, StoreHolder, _feed, _mark_origin

_lock = threading.Lock()
_statement_observers: list[Callable[[StoreHolder, str, bool], None]] = []


def add_statement_observer(fn: Callable[[StoreHolder, str, bool], None]) -> None:
    """Call ``fn(holder, sql, many)`` before every counted statement a repository executes (see ``is_counted``)."""
    with _lock:
        _statement_observers.append(fn)


def remove_statement_observer(fn: Callable[[StoreHolder, str, bool], None]) -> None:
    with _lock:
        if fn in _statement_observers:
            _statement_observers.remove(fn)


_UNCOUNTED = frozenset({"BEGIN", "COMMIT", "END", "ROLLBACK", "SAVEPOINT", "RELEASE", "PRAGMA"})


def is_counted(sql: str) -> bool:
    """Whether a statement counts toward a statement budget: everything except transaction control and PRAGMAs."""
    head = sql.lstrip().split(None, 1)
    return bool(head) and head[0].upper().rstrip(";") not in _UNCOUNTED


class TrackedCursor:
    """The cursor ``TrackedConnection`` returns: a row fetch that raises marks the error with the lending connection's
    store and file (``_mark_origin``), as ``execute`` does, so an error a step raises after ``execute`` returned is
    charged to the right store. A cursor consumed by another store's ``executemany`` marks its own store first. It
    exposes no way to run a statement (no ``execute``, ``connection``): every statement goes through the connection,
    which counts and marks it."""

    __slots__ = ("_cur", "_file", "_path")

    def __init__(self, cur: sqlite3.Cursor, path: Path, file: str) -> None:
        self._cur = cur
        self._path = path
        self._file = file

    @property
    def rowcount(self) -> int:
        return self._cur.rowcount

    @property
    def lastrowid(self) -> Optional[int]:
        return self._cur.lastrowid

    @property
    def description(self) -> Any:
        return self._cur.description

    def close(self) -> None:
        self._cur.close()

    def _fetch(self, fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except sqlite3.DatabaseError as exc:
            _mark_origin(exc, self._path, self._file)
            raise

    def fetchone(self) -> Any:
        return self._fetch(self._cur.fetchone)

    def fetchmany(self, size: int = 1) -> list[Any]:
        return self._fetch(self._cur.fetchmany, size)

    def fetchall(self) -> list[Any]:
        return self._fetch(self._cur.fetchall)

    def __iter__(self) -> TrackedCursor:
        return self

    def __next__(self) -> Any:
        return self._fetch(next, self._cur)


class TrackedConnection:
    """The connection a repository statement runs on while the factory is installed: ``execute``/``executemany``
    report each counted statement to the statement observers, then run it. ``after_commit`` (write transactions only)
    queues a callable the holder runs once the transaction committed and its writer lock is released."""

    __slots__ = ("_after", "_conn", "_holder", "file")

    def __init__(self, conn: sqlite3.Connection, holder: StoreHolder, file: str,
                 after: Optional[list[Callable[[], None]]] = None) -> None:
        self._conn = conn
        self._holder = holder
        self.file = file
        self._after = after

    def _observe(self, sql: str, many: bool) -> None:
        observers = _statement_observers
        if observers and is_counted(sql):
            for fn in tuple(observers):
                fn(self._holder, sql, many)

    def execute(self, sql: str, params: Any = ()) -> TrackedCursor:
        self._observe(sql, False)
        try:
            return TrackedCursor(self._conn.execute(sql, params), self._holder.db_path, self.file)
        except sqlite3.DatabaseError as exc:
            _mark_origin(exc, self._holder.db_path, self.file)
            raise

    def executemany(self, sql: str, seq_of_params: Any) -> TrackedCursor:
        self._observe(sql, True)
        if type(seq_of_params) not in (list, tuple):
            seq_of_params = _feed(seq_of_params)
        try:
            return TrackedCursor(self._conn.executemany(sql, seq_of_params), self._holder.db_path, self.file)
        except sqlite3.DatabaseError as exc:
            if not getattr(exc, _FED, False):
                _mark_origin(exc, self._holder.db_path, self.file)
            raise

    @property
    def in_transaction(self) -> bool:
        return self._conn.in_transaction

    def after_commit(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` after this write transaction commits (never after a rollback), outside the writer lock."""
        if self._after is None:
            raise RuntimeError("after_commit is only available inside a write transaction")
        self._after.append(fn)


def lend(conn: sqlite3.Connection, holder: StoreHolder, file: str,
         after: Optional[list[Callable[[], None]]]) -> Any:
    """The holder's ``_lend_factory``: a write always runs on a ``TrackedConnection``; a read only while an observer
    is attached (else the raw reader, as production lends it)."""
    if file == "read" and not _statement_observers:
        return conn
    return TrackedConnection(conn, holder, file, after)


def install() -> None:
    """Route every holder's lent connections through ``lend`` (idempotent)."""
    _holder._lend_factory = lend


def uninstall() -> None:
    """Back to production lending (no factory)."""
    _holder._lend_factory = None


def installed() -> bool:
    return _holder._lend_factory is lend
