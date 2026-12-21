"""Publish only after all applicable ladder work, independent of layout settlement."""

from sqlite3 import Connection, Error

from hermes_upgrade.passes.state_open_memory import (
    State,
    ladder_version,
)

ROUTINE = "state-version-advance"
SINCE = "0.23.1"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return state.extra.fts5 and 25 <= ladder_version(db, state) < 33


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1124-1125; changes: publisher veto and scoped stop.
def run(db: Connection, state: State) -> None:
    if pending(db, state):
        try:
            db.execute("UPDATE schema_version SET version=33")
        except Error:
            state.stop("S11", "Schema version could not be published; open stopped.")
