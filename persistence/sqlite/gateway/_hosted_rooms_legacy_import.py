"""One-shot import of the pre-isolation ``hosted_room*`` rows of the root ``state.db`` into ``shared-state.db``.

The first open of a ``shared-state.db`` copies the rows its sibling ``state.db`` holds across once; the marker row
keeps that a one-shot step, because a purge in this store must never be undone by re-importing rows the root
``state.db`` still holds.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from session_rules.hosted_rooms import clock
from sqlite_support import read_only_db_uri

from ._hosted_rooms_common import table_columns, table_exists

__all__ = ["import_legacy_rooms", "settled"]

# Main's logger name for the room import.
logger = logging.getLogger("gateway.hosted_rooms_legacy_import")

SOURCE_NAME = "state.db"
MARKER_TABLE = "hosted_room_legacy_imports"
# Liveness state, never copied: a lease is a ~15s heartbeat plus a process generation, so a copied
# lease names a process that is gone. The driver claims a fresh one instead.
_SKIP_TABLES = frozenset({"hosted_room_driver_leases", "hosted_room_router_claims"})
# Sources this process could not import (unreadable file, rows the target refused). Every store open
# re-checks readiness, so without this a broken legacy file would re-run the copy and re-warn on
# every poll; the retry happens on the next process start instead.
_failed_sources: set[Path] = set()


def source_path(db_path: Path) -> Path | None:
    """The pre-isolation store for ``db_path``, or ``None`` when this database has no predecessor: only a
    ``shared-state.db`` has one."""
    return db_path.with_name(SOURCE_NAME) if db_path.name == "shared-state.db" else None


def settled(conn: sqlite3.Connection, db_path: Path) -> bool:
    """True once the import for this database has been recorded, given up on for this process, or never applies."""
    source = source_path(db_path)
    if source is None or source in _failed_sources:
        return True
    return table_exists(conn, MARKER_TABLE) and conn.execute(
        f"SELECT 1 FROM {MARKER_TABLE} WHERE source=?", (SOURCE_NAME,)).fetchone() is not None


def _select_expressions(legacy: sqlite3.Connection, target: sqlite3.Connection, name: str) -> list[tuple[str, str]]:
    """``(target column, source expression)`` pairs for copying ``name``.

    Columns only the target has take the same default the in-place column migration applies, so a
    legacy layout from before the actor/authority columns imports instead of tripping NOT NULL.
    Columns only the source has are dropped; columns the target added without a default are left
    to its DDL default.
    """
    from ._hosted_rooms_schema import _LEGACY_COLUMNS

    defaults = {(table, column): default for table, column, _, default in _LEGACY_COLUMNS if default is not None}
    source_columns = [str(row[1]) for row in legacy.execute(f"PRAGMA table_info({name})")]
    target_columns = table_columns(target, name)
    pairs = [(column, column) for column in source_columns if column in target_columns]
    pairs.extend((column, default) for (table, column), default in defaults.items()
                 if table == name and column in target_columns and column not in source_columns)
    return pairs


def _copy_rows(target: sqlite3.Connection, source: Path, *, only: frozenset[str] | None = None) -> int:
    """Copy every room ``target`` does not have yet, with all of its child rows; returns rooms copied.
    ``only``: copy just these room ids and no install-wide (room-less) table rows.

    A room id present in both stores is skipped as a unit: grafting the legacy events under this
    store's room would leave ``next_seq`` behind ``MAX(seq)`` and every later append colliding.
    Room-scoped tables therefore use a plain INSERT: a row the target refuses raises and aborts
    the whole import rather than being dropped in silence. A table this store has not created yet
    (the driver, policy and replica schemas are later steps) is created from the source's own DDL so
    its rows survive the upgrade too.
    """
    from ._hosted_rooms_schema import _EVENT_BYTES_BACKFILL

    copied_rooms: list[str] = []
    existing = {str(row[0]) for row in target.execute("SELECT room_id FROM hosted_rooms")}
    with closing(sqlite3.connect(read_only_db_uri(source), uri=True, timeout=10)) as legacy:
        names = [str(row[0]) for row in legacy.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'hosted_room*'")]
        # Parents first: hosted_room_events carries a foreign key into hosted_rooms.
        for name in sorted(names, key=lambda name: (name != "hosted_rooms", name)):
            if name in _SKIP_TABLES or name == MARKER_TABLE or name.endswith(("_next", "_migrating")):
                continue
            if not table_exists(target, name):
                target.execute(str(legacy.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()[0]))
            pairs = _select_expressions(legacy, target, name)
            if not pairs:
                continue
            columns = [column for column, _ in pairs]
            rows = legacy.execute(f"SELECT {', '.join(expr for _, expr in pairs)} FROM {name}")
            if "room_id" in columns:
                room_index = columns.index("room_id")
                rows = (row for row in rows if str(row[room_index]) not in existing
                        and (only is None or str(row[room_index]) in only))
                verb = "INSERT"
            elif only is not None:
                continue
            else:
                verb = "INSERT OR IGNORE"
            if name == "hosted_rooms":
                rows = list(rows)
                copied_rooms = [str(row[room_index]) for row in rows]
            target.executemany(
                f"{verb} INTO {name} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})", rows)
        if copied_rooms and "event_bytes" not in table_columns(legacy, "hosted_rooms"):
            target.execute(
                _EVENT_BYTES_BACKFILL.format(where=f"room_id IN ({', '.join('?' * len(copied_rooms))})"), copied_rooms)
    return len(copied_rooms)


def import_legacy_rooms(conn: sqlite3.Connection, db_path: Path) -> None:
    """Copy the pre-isolation rows in once, then record the marker; never fails the open.

    The copy runs inside the caller's schema transaction under its own savepoint, so a crash or a
    refused row leaves either both the copied rows and the marker or neither. A copy that trips the
    live-name index -- the source holding duplicate live names (the shape #140805 reports users
    hold today), or one side holding a name the other already earned -- comes across whole: the
    copy yields the index to it, and the rooms step defers that index as for any other store that
    already holds twins.
    """
    source = source_path(db_path)
    if source is None or settled(conn, db_path):
        return
    conn.execute("SAVEPOINT legacy_import")
    try:
        copied = _copy_rows(conn, source) if source.is_file() else 0
    except (OSError, sqlite3.Error) as exc:
        # A locked, unreadable or incompatible legacy store must not take hosted rooms down with
        # it: drop the partial copy, leave the marker unset, retry on the next process start.
        conn.execute("ROLLBACK TO legacy_import")
        copied = None
        # One special case: the target earns the live-name index before the source's rows arrive,
        # so a copy tripping live-name uniqueness is refused mid-way and the whole copy rolls back
        # -- one duplicate name would then lose every room, on every start. The duplicate can sit
        # on either side: the source holds two live rooms of one name (the shape #140805 reports
        # users hold today), or the source holds one and the shared store earned the other while
        # the import was retrying. Asking where the pair comes from only narrows when the guard
        # yields; a guard that costs the store its rooms on upgrade is a worse outcome than the
        # drift it prevents, so any IntegrityError yields: drop the index and retry the copy once.
        # If the held name was the only trouble, every row lands and the rooms step defers the
        # index exactly as it does for a store that already holds twins -- warns once per process,
        # refuses fresh twins at the verb, and builds the index itself once the operator disbands
        # a duplicate. If anything else was wrong the retry fails too: the rollback restores the
        # whole copy, index and all, and this gives up as before.
        if isinstance(exc, sqlite3.IntegrityError):
            from ._hosted_rooms_schema import _LIVE_NAME_INDEX
            conn.execute(f"DROP INDEX IF EXISTS {_LIVE_NAME_INDEX}")
            try:
                copied = _copy_rows(conn, source)
            except (OSError, sqlite3.Error):
                conn.execute("ROLLBACK TO legacy_import")
            else:
                logger.info(
                    "hosted rooms: the pre-isolation %s tripped the shared store's one-live-room-per-name "
                    "index on copy; imported every room whole and left %s for the rooms step to defer until "
                    "the duplicate live names are disbanded",
                    source, _LIVE_NAME_INDEX)
        if copied is None:
            conn.execute("RELEASE legacy_import")
            _failed_sources.add(source)
            logger.warning("hosted rooms: could not import the pre-isolation %s (%s); will retry on the next start",
                           source, exc)
            return
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {MARKER_TABLE} (source TEXT PRIMARY KEY, imported_at REAL NOT NULL, rooms INTEGER NOT NULL)")
    conn.execute(
        f"INSERT OR IGNORE INTO {MARKER_TABLE} (source, imported_at, rooms) VALUES (?, ?, ?)",
        (SOURCE_NAME, clock(None), copied))
    conn.execute("RELEASE legacy_import")
    if copied:
        logger.info("hosted rooms: imported %d pre-isolation Group Chat(s) from %s", copied, source)
