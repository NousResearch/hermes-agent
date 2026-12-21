"""Seed version 31 and fresh provenance."""

from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State, stamp_at_entry

from .since_0_22_3 import pending as _pending

ROUTINE = "state-fresh-version"
SINCE = "0.21.6"


# Original: the fresh branch is shared with version 32.
def pending(db: Connection, state: State) -> bool:
    return _pending(db, state)


# Copied from hermes-agent v0.21.6 hermes_state_schema.py:988-1000; changes: machine UUID and clock.
def run(db: Connection, state: State) -> None:
    stamp_at_entry(db, state)
    if state.extra.ladder_version is not None or not sqlitex.has_column(db, "schema_version", "version"):
        return
    try:
        db.execute("INSERT INTO schema_version (version) VALUES (?)", (31,))
        db.executemany(
            "INSERT OR IGNORE INTO state_meta (key, value) VALUES (?, ?)",
            [
                ("store_instance_id", state.machine.new_uuid()),
                ("store_created_at_utc", state.machine.now().isoformat()),
                ("message_uid_backfill", "1"),
            ],
        )
    except Error:
        state.stop("Q01", "Fresh state.db version or provenance could not be published; open stopped.")
