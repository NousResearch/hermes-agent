"""Publish layout only when no outstanding frontier, trash or empty index contradicts it."""

from sqlite3 import Connection

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    has_meta,
    meta,
    present,
    put,
)
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f
from hermes_upgrade.routines.fts_reconcile_search_schema.ddl import FTS_VTABLE_LAYOUTS

ROUTINE = "fts-stamp-layout"
SINCE = "0.22.3"


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:996-1019; changes: guard newer stamps.
def pending(db: Connection, state: State) -> bool:
    if not state.extra.fts5 or not has_meta(db) or present(db, "fts_stale") or present(db, f.HIGH):
        return False
    stamp = meta(db, "fts_storage_version")
    if stamp == "3" or (isinstance(stamp, str) and stamp.isdecimal() and int(stamp) > 3):
        return False
    for table in (f.WORD, f.TRI):
        if f.stored(db, table) not in ("", FTS_VTABLE_LAYOUTS[table][-1]):
            return False
    if f.stored(db, f.WORD) and f.stored(db, "messages_fts_src") != f.VIEW:
        return False
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name LIKE ? ESCAPE '\\' LIMIT 1",
        (r"fts\_v22\_trash\_%",),
    ).fetchone():
        return False
    return not (
        sqlitex.table_exists(db, "messages_fts_docsize")
        and sqlitex.table_exists(db, "messages")
        and db.execute("SELECT 1 FROM messages LIMIT 1").fetchone()
        and not db.execute("SELECT 1 FROM messages_fts_docsize LIMIT 1").fetchone()
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:996-1018; changes: retain later stamps.
def run_initial(db: Connection, state: State) -> None:
    if pending(db, state):
        put(db, "fts_storage_version", "3")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:996-1018; changes: retain later stamps.
def run_reprobe(db: Connection, state: State) -> None:
    if pending(db, state):
        put(db, "fts_storage_version", "3")
