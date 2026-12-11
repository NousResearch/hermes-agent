"""Seed identity and done keys only on the no-row branch."""

from sqlite3 import Connection

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    version,
)

ROUTINE = "state-fresh-version"
SINCE = "0.23.1"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return sqlitex.has_column(db, "schema_version", "version") and version(db) is None


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:972-985; changes: fold constants.
def run(db: Connection, state: State) -> None:
    if pending(db, state):
        db.execute("INSERT INTO schema_version(version) VALUES(33)")
        db.executemany(
            "INSERT OR IGNORE INTO state_meta(key,value) VALUES(?,?)",
            [
                ("store_instance_id", state.machine.new_uuid()),
                ("store_created_at_utc", state.machine.now().isoformat()),
                ("message_uid_backfill", "1"),
                ("legacy_refusal_repair", "1"),
            ],
        )
