"""Atomic word-index realignment, including a reintroduced retired marker."""

from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f
from hermes_upgrade.routines.fts_reconcile_search_schema import prepare

from . import since_0_22_3

MARKER = "fts_tool_full_content_high_water"


# Copied from hermes-agent v0.23.3 persistence/sqlite/_schema.py:417-431; changes: staged guard.
def pending(db: Connection, state: State) -> bool:
    return since_0_22_3.pending(db, state) or f.marker_only_alignment(db, state)


# An offline savepoint preserves the transaction for both populated and empty stores.
# Copied from hermes-agent v0.23.3 persistence/sqlite/_schema.py:433-484; changes: no live admission.
def run(db: Connection, state: State) -> None:
    prepare(db, state)
    if state.extra.search_blocked or not pending(db, state):
        return
    try:
        with sqlitex.savepoint(db):
            populated = db.execute("SELECT 1 FROM messages LIMIT 1").fetchone() is not None
            since_0_22_3._align(db, state, populated=populated)
    except Error:
        state.stop("F04", "Word-source alignment failed; open stopped.")
