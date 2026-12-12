"""Publish the schema-30 rung after applicable search conversion."""

from sqlite3 import Connection, Error

from hermes_upgrade.passes.state_open_memory import State, ladder_version

ROUTINE = "state-version-advance"
SINCE = "0.21.1"


# Original: admit only supported older schema stamps with FTS5.
def pending(db: Connection, state: State) -> bool:
    return state.extra.fts5 and 25 <= ladder_version(db, state) < 30


# Copied from hermes-agent v2026.9.21 hermes_state_schema.py:1097-1101; changes: scoped stop.
def run(db: Connection, state: State) -> None:
    if pending(db, state):
        try:
            db.execute("UPDATE schema_version SET version = ?", (30,))
        except Error:
            state.stop("Q01", "Schema version could not be published; open stopped.")
