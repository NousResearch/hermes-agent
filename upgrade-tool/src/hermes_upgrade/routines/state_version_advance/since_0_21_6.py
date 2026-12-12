"""Publish schema 31 independently of search layout."""

from sqlite3 import Connection, Error

from hermes_upgrade.passes.state_open_memory import State, ladder_version

ROUTINE = "state-version-advance"
SINCE = "0.21.6"


# Original: constrain this publisher to the supported floor and its target version.
def pending(db: Connection, state: State) -> bool:
    return state.extra.fts5 and 25 <= ladder_version(db, state) < 31


# Copied from hermes-agent v0.22.1 hermes_state_schema.py:1107-1111; changes: scoped stop.
def run(db: Connection, state: State) -> None:
    if pending(db, state):
        try:
            db.execute("UPDATE schema_version SET version = ?", (31,))
        except Error:
            state.stop("Q01", "Schema version could not be published; open stopped.")
