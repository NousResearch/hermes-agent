"""Recover hidden history on older nullable active columns."""

from sqlite3 import Connection, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
)

ROUTINE = "messages-null-active"
SINCE = "0.20.0"


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:954-962; changes: guard missing column.
def pending(db: Connection, state: State) -> bool:
    return (
        sqlitex.has_column(db, "messages", "active")
        and db.execute("SELECT 1 FROM messages WHERE active IS NULL LIMIT 1").fetchone() is not None
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:958-960; changes: split probe.
def run(db: Connection, state: State) -> None:
    with state.suppressed(OperationalError, source="v0.23.1:hermes_state_schema.py:958-960"):
        if pending(db, state):
            db.execute("UPDATE messages SET active = 1 WHERE active IS NULL")
