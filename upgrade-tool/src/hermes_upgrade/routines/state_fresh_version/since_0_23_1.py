"""Seed identity and done keys only on the no-row branch."""

from sqlite3 import Connection

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    version,
)
from hermes_upgrade.routines.state_ladder import fresh

ROUTINE = "state-fresh-version"
SINCE = "0.23.1"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return sqlitex.has_column(db, "schema_version", "version") and version(db) is None


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:972-985; changes: shared seed; scoped stop.
def run(db: Connection, state: State) -> None:
    fresh(db, state, stamp=33)
