"""Stamp eligible version-3 storage inside the existing-version ladder."""

from sqlite3 import Connection, Error

from hermes_upgrade.passes.state_open_memory import State, has_meta, meta, present, put, version
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f

from .since_0_22_3 import _empty_with_messages

ROUTINE = "fts-stamp-layout"
SINCE = "0.21.4"


# Copied from hermes-agent v0.22.1 hermes_state_schema.py:1090-1105; changes: staged guard.
def pending(db: Connection, state: State) -> bool:
    if not state.extra.fts5 or version(db) is None or not has_meta(db):
        return False
    if f.inline(db) or "tool_calls" in f.stored(db, f.TRI, "table").lower() or present(db, f.HIGH):
        return False
    if state.extra.search_blocked:
        return False
    marker = meta(db, "fts_storage_version")
    if marker == "3" or (isinstance(marker, str) and marker.isdecimal() and int(marker) > 3):
        return False
    trash = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name GLOB 'fts_v22_trash_*' LIMIT 1"
    ).fetchone()
    return not trash and not _empty_with_messages(db)


# Copied from hermes-agent v0.22.1 hermes_state_schema.py:1100-1105; changes: scoped stop.
def run(db: Connection, state: State) -> None:
    if state.extra.original_version is None or not pending(db, state):
        return
    try:
        put(db, "fts_storage_version", "3")
    except Error:
        state.stop("F04", "FTS layout stamp could not be published; open stopped.")
