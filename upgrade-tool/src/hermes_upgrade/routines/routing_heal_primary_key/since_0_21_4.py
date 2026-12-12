"""Restore scoped upserts, keeping the latest entry per normalized key."""

from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
)

ROUTINE = "routing-heal-primary-key"
SINCE = "0.21.4"


TABLE = "gateway_routing"


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:821-839; changes: probe independently.
def pending(db: Connection, state: State) -> bool:
    key = sqlitex.state_primary_key(db, TABLE)
    return key is not None and key != ("scope", "session_key")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:827-839; changes: generic rebuild.
def run(db: Connection, state: State) -> None:
    try:
        _heal(db, state)
    except Error:
        state.stop("Q01", "Routing primary key rebuild failed; schema open stopped.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:778-808,821-839;
# changes: engine owns the transaction and quotes the rename identifiers.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:821-839; changes: engine transaction; quote rename.
def _heal(db: Connection, state: State) -> None:
    if pending(db, state):
        sqlitex.rebuild_renaming_old(
            db,
            TABLE,
            TABLE + "_legacy_pk",
            """CREATE TABLE gateway_routing (
    scope TEXT NOT NULL DEFAULT '',
    session_key TEXT NOT NULL,
    entry_json TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (scope, session_key)
)""",
            "INSERT OR REPLACE INTO gateway_routing (scope, session_key, entry_json, updated_at) "
            "SELECT COALESCE(scope, ''), session_key, entry_json, updated_at "
            "FROM gateway_routing_legacy_pk ORDER BY updated_at ASC",
        )
