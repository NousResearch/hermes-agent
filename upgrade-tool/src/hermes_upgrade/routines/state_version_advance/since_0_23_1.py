"""Publish only after all applicable ladder work, independent of layout settlement."""

from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import (
    State,
    version,
)

ROUTINE = "state-version-advance"
SINCE = "0.23.1"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return state.extra.fts5 and 25 <= (version(db) or 0) < 33


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1124-1125; changes: publisher veto in framework.
def run(db: Connection, state: State) -> None:
    if pending(db, state):
        db.execute("UPDATE schema_version SET version=33")
