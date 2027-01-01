"""Shared SQLite primitives for the small per-profile / board stores.

``open_db`` (from ``sqlite_support``) is the one connect + PRAGMA stack; ``transaction`` is the one
commit-and-ALWAYS-close shape. Every hand-rolled ``_connect``/``_transaction`` pair used to re-carry
the #69567 fix (a ``with conn:`` only commits — it never closes, so each call leaked a connection
and its WAL/SHM fds until GC, exhausting ``RLIMIT_NOFILE`` on long-running gateways) and at least
one copy missed it.

These are also the only two places SQLite's lock and commit cost can be attributed to a store, so
with ``database.telemetry`` on (see ``sqlite_telemetry``) ``BEGIN IMMEDIATE`` is timed into
``sqlite_lock_wait_seconds`` and ``COMMIT``/``ROLLBACK`` into ``sqlite_commit_seconds``, keyed by the
``db_label`` and journal mode ``open_db`` stamped on the connection. Instrumentation only: the
commit / rollback / always-close contract below is unchanged.
"""

from __future__ import annotations

import contextlib
import sqlite3
from typing import Iterator

import sqlite_telemetry
from sqlite_support import add_column_if_missing, open_db

__all__ = ["add_column_if_missing", "open_db", "transaction", "write_txn"]


def _begin_immediate(conn: sqlite3.Connection, db_label: str, journal_mode: str) -> None:
    """``BEGIN IMMEDIATE`` — the one statement that waits for the write lock, so time exactly it."""
    if not sqlite_telemetry.enabled():
        conn.execute("BEGIN IMMEDIATE")
        return
    started_ns = sqlite_telemetry.now_ns()
    try:
        conn.execute("BEGIN IMMEDIATE")
    finally:
        # Recorded on failure too: a busy timeout *is* lock wait, and the p99 has to show it. The
        # single ``sqlite_busy_timeout_total`` increment comes from the connection itself.
        sqlite_telemetry.record_lock_wait(
            db_label, "begin_immediate", (sqlite_telemetry.now_ns() - started_ns) / 1e9,
            journal_mode=journal_mode)


def _end_transaction(conn: sqlite3.Connection, db_label: str, journal_mode: str, *,
                     kind: str, statements: bool) -> None:
    """``COMMIT``/``ROLLBACK``, timed into ``sqlite_commit_seconds`` as ``kind``.

    ``statements=True`` issues the explicit SQL (the long-lived-connection shape, where a guarded
    ``ROLLBACK`` must not shadow the error that caused it); otherwise the DB-API calls are used,
    which are no-ops when the body already committed.
    """
    timed = sqlite_telemetry.enabled()
    started_ns = sqlite_telemetry.now_ns() if timed else 0
    try:
        if statements:
            if kind == "commit":
                conn.execute("COMMIT")
            else:
                with contextlib.suppress(sqlite3.OperationalError):
                    conn.execute("ROLLBACK")
        elif kind == "commit":
            conn.commit()
        else:
            with contextlib.suppress(sqlite3.OperationalError):
                conn.rollback()
    finally:
        if timed:
            sqlite_telemetry.record_commit(
                db_label, kind, (sqlite_telemetry.now_ns() - started_ns) / 1e9,
                journal_mode=journal_mode)


@contextlib.contextmanager
def transaction(conn: sqlite3.Connection, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """Commit on success, roll back on error, and ALWAYS close ``conn`` (see the module docstring)."""
    db_label, journal_mode = sqlite_telemetry.connect_factory(conn)
    try:
        if immediate:
            _begin_immediate(conn, db_label, journal_mode)
        yield conn
        _end_transaction(conn, db_label, journal_mode, kind="commit", statements=False)
    except BaseException:
        _end_transaction(conn, db_label, journal_mode, kind="rollback", statements=False)
        raise
    finally:
        conn.close()


@contextlib.contextmanager
def write_txn(conn: sqlite3.Connection):
    """An IMMEDIATE write transaction on a long-lived connection (stays open). The explicit ROLLBACK is
    guarded so a SQLite auto-rollback (no transaction left under EIO / contention / corruption) cannot
    shadow the original error."""
    db_label, journal_mode = sqlite_telemetry.connect_factory(conn)
    _begin_immediate(conn, db_label, journal_mode)
    try:
        yield conn
    except Exception:
        _end_transaction(conn, db_label, journal_mode, kind="rollback", statements=True)
        raise
    else:
        _end_transaction(conn, db_label, journal_mode, kind="commit", statements=True)
