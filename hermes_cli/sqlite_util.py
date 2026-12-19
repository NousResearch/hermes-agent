"""Shared SQLite primitives for the small per-profile / board stores.

``open_db`` (from ``sqlite_support``) is the one connect + PRAGMA stack; ``transaction`` is the one
commit-and-ALWAYS-close shape. Every hand-rolled ``_connect``/``_transaction`` pair used to re-carry
the #69567 fix (a ``with conn:`` only commits — it never closes, so each call leaked a connection
and its WAL/SHM fds until GC, exhausting ``RLIMIT_NOFILE`` on long-running gateways) and at least
one copy missed it.
"""

from __future__ import annotations

import contextlib
import sqlite3
from typing import Iterator

from sqlite_support import (
    add_column_if_missing,
    get_user_version,
    initialize_if_outdated,
    open_db,
    set_user_version,
)

__all__ = [
    "add_column_if_missing",
    "get_user_version",
    "initialize_if_outdated",
    "open_db",
    "set_user_version",
    "transaction",
    "write_txn",
]


@contextlib.contextmanager
def transaction(conn: sqlite3.Connection, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """Commit on success, roll back on error, and ALWAYS close ``conn`` (see the module docstring)."""
    try:
        if immediate:
            conn.execute("BEGIN IMMEDIATE")
        with conn:
            yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def write_txn(conn: sqlite3.Connection):
    """An IMMEDIATE write transaction on a long-lived connection (stays open). The explicit ROLLBACK is
    guarded so a SQLite auto-rollback (no transaction left under EIO / contention / corruption) cannot
    shadow the original error."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.OperationalError:
            pass
        raise
    else:
        conn.execute("COMMIT")
