"""Only an actual constraint collision authorizes title repair."""

from sqlite3 import Connection, Error, IntegrityError, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import RollbackGroup
from hermes_upgrade.passes.state_open_memory import (
    State,
)

ROUTINE = "state-title-unique"
SINCE = "0.21.6"


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:136-138; changes: constant renamed.
INDEX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_title_unique ON sessions(title) WHERE title IS NOT NULL"
)


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return sqlitex.has_column(db, "sessions", "title") and not sqlitex.index_exists(
        db, "idx_sessions_title_unique"
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1198-1234; changes: group rollback via framework.
def run_attempt(db: Connection, state: State) -> None:
    if pending(db, state):
        try:
            with state.suppressed(OperationalError, source="v0.23.1:hermes_state_schema.py:1198-1234"):
                db.execute(INDEX)
        except IntegrityError:
            state.extra.title_collision = True


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1198-1234; changes: group rollback via framework.
def run_retry(db: Connection, state: State) -> None:
    if state.extra.title_collision:
        try:
            db.execute(INDEX)
        except Error:
            state.hold("S11", "Title index retry failed; retained the original titles.")
            raise RollbackGroup from None
        finally:
            state.extra.title_collision = False
