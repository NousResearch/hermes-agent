"""The SQL helpers the hosted-room repositories share inside their transactions, and the epoch fence of the owner verbs, which refuses a stale epoch as the contract's ``FenceStale``."""

from __future__ import annotations

import os
import sqlite3
import threading
from collections import OrderedDict

from persistence import FenceStale
from persistence.core.errors import StaleFenceKind

__all__ = ["_epoch", "clear_table_columns_cache", "fenced_update", "table_columns", "table_exists"]

_TABLE_COLUMNS_CACHE_MAX = 512
_TABLE_COLUMNS_LOCK = threading.Lock()
_TABLE_COLUMNS_CACHE: OrderedDict[tuple[str, int, int, int, str], frozenset[str]] = OrderedDict()


def clear_table_columns_cache() -> None:
    """Drop cached ``PRAGMA table_info`` column sets (tests and explicit resets)."""
    with _TABLE_COLUMNS_LOCK:
        _TABLE_COLUMNS_CACHE.clear()


def fenced_update(conn: sqlite3.Connection, sql: str, params: tuple, error: Exception) -> None:
    """Run a compare-and-swap UPDATE; anything but exactly one row means the fence was lost."""
    if conn.execute(sql, params).rowcount != 1:
        raise error


def table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    return row is not None


def _main_db_file(conn: sqlite3.Connection) -> str:
    for row in conn.execute("PRAGMA database_list"):
        if row[1] == "main":
            return str(row[2] or "")
    return ""


def table_columns(conn: sqlite3.Connection, table: str) -> frozenset[str]:
    """Return ``table``'s column names, cached per ``(db_file, dev, ino, schema_version, table)``."""
    db_file = _main_db_file(conn)
    if not db_file:
        return frozenset(row[1] for row in conn.execute(f"PRAGMA table_info({table})"))
    try:
        st = os.stat(db_file)
    except OSError:
        return frozenset(row[1] for row in conn.execute(f"PRAGMA table_info({table})"))
    sv_row = conn.execute("PRAGMA main.schema_version").fetchone()
    schema_version = int(sv_row[0]) if sv_row is not None else 0
    key = (db_file, st.st_dev, st.st_ino, schema_version, table)
    with _TABLE_COLUMNS_LOCK:
        cached = _TABLE_COLUMNS_CACHE.get(key)
        if cached is not None:
            _TABLE_COLUMNS_CACHE.move_to_end(key)
            return cached
    columns = frozenset(row[1] for row in conn.execute(f"PRAGMA table_info({table})"))
    if columns:
        with _TABLE_COLUMNS_LOCK:
            _TABLE_COLUMNS_CACHE[key] = columns
            _TABLE_COLUMNS_CACHE.move_to_end(key)
            while len(_TABLE_COLUMNS_CACHE) > _TABLE_COLUMNS_CACHE_MAX:
                _TABLE_COLUMNS_CACHE.popitem(last=False)
    return columns


def _epoch(conn: sqlite3.Connection, epoch: int) -> None:
    row = conn.execute('SELECT epoch FROM runtime_epoch WHERE singleton=1').fetchone()
    if type(epoch) is not int or row is None or row[0] != epoch:
        raise FenceStale(StaleFenceKind.STALE_EPOCH, "runtime_epoch", "singleton")
