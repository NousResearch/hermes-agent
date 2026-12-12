"""Publish layout only when no outstanding frontier, trash or empty index contradicts it."""

from sqlite3 import Connection, Error, OperationalError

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


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:996-1019 and hermes_state_fts.py:105-114;
# changes: guard newer stamps, use staged inspection instead of holder flags.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:996-1019; changes: staged adaptation (see above).
def pending(db: Connection, state: State) -> bool:
    if not state.extra.fts5 or not has_meta(db) or present(db, "fts_stale") or present(db, f.HIGH):
        return False
    stamp = meta(db, "fts_storage_version")
    if stamp == "3" or (isinstance(stamp, str) and stamp.isdecimal() and int(stamp) > 3):
        return False
    for table in (f.WORD, f.TRI):
        if f.stored(db, table, "table") not in ("", FTS_VTABLE_LAYOUTS[table][-1]):
            return False
    if f.stored(db, f.WORD, "table") and f.stored(db, "messages_fts_src", "view") != f.VIEW:
        return False
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name LIKE ? ESCAPE '\\' LIMIT 1",
        (r"fts\_v22\_trash\_%",),
    ).fetchone():
        return False
    return not _empty_with_messages(db)


# Copied from hermes-agent v0.23.1 hermes_state_search.py:521-530; changes: no live lock.
def _empty_with_messages(db: Connection) -> bool:
    try:
        return bool(db.execute("SELECT EXISTS(SELECT 1 FROM messages)").fetchone()[0]) and not db.execute(
            "SELECT EXISTS(SELECT 1 FROM messages_fts_docsize)"
        ).fetchone()[0]
    except OperationalError:
        return False


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:996-1018; changes: retain later stamps.
def run_initial(db: Connection, state: State) -> None:
    if pending(db, state):
        try:
            put(db, "fts_storage_version", "3")
        except Error:
            state.stop("F04", "FTS layout stamp could not be published; open stopped.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:996-1018; changes: retain later stamps.
def run_reprobe(db: Connection, state: State) -> None:
    run_initial(db, state)
