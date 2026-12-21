"""Seed the version-32 store's provenance only on the fresh branch."""

from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State, stamp_at_entry, version

ROUTINE = "state-fresh-version"
SINCE = "0.22.3"


# Original: read-only eligibility probe.
def pending(db: Connection, state: State) -> bool:
    return sqlitex.has_column(db, "schema_version", "version") and version(db) is None


# Copied from hermes-agent v0.22.3 hermes_state_schema.py:1006-1016; changes: machine UUID/clock, scoped stop.
def run(db: Connection, state: State) -> None:
    stamp_at_entry(db, state)
    if state.extra.ladder_version is not None or not sqlitex.has_column(db, "schema_version", "version"):
        return
    try:
        db.execute("INSERT INTO schema_version (version) VALUES (?)", (32,))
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
