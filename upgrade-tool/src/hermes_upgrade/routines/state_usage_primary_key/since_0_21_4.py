"""Restore the task dimension without joining away orphaned usage rows."""

from sqlite3 import Connection, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
)

from .ddl import COPY_SQL, HEAL_DDL, INDEX_SQL

ROUTINE = "state-usage-primary-key"
SINCE = "0.21.4"


TABLE = "session_model_usage"


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:842-895; changes: FK and transaction in binding.
def pending(db: Connection, state: State) -> bool:
    key = sqlitex.state_primary_key(db, TABLE)
    return key is not None and "task" not in key


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:842-895; changes: FK and transaction in binding.
def run(db: Connection, state: State) -> None:
    if pending(db, state):
        with state.suppressed(OperationalError, source="v0.23.1:hermes_state_schema.py:862-895"):
            sqlitex.rebuild_renaming_old(db, TABLE, TABLE + "_legacy_pk", HEAL_DDL, COPY_SQL, INDEX_SQL)
