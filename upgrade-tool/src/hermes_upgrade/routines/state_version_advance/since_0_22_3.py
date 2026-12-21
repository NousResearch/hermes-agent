"""Publish schema 32 after the applicable data migrations."""

from sqlite3 import Connection, Error

from hermes_upgrade.passes.state_open_memory import State, ladder_version

ROUTINE = "state-version-advance"
SINCE = "0.22.3"


# Original: read-only eligibility probe within the supported floor.
def pending(db: Connection, state: State) -> bool:
    return state.extra.fts5 and 25 <= ladder_version(db, state) < 32


# Copied from hermes-agent v0.22.3 hermes_state_schema.py:1133-1137; changes: rung failures hold publisher.
def run(db: Connection, state: State) -> None:
    if pending(db, state):
        try:
            db.execute("UPDATE schema_version SET version = ?", (32,))
        except Error:
            state.stop("Q01", "Schema version could not be published; open stopped.")
