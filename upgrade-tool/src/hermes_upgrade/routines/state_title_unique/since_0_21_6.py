"""Only an actual constraint collision authorizes title repair."""

from sqlite3 import Connection, Error, IntegrityError, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    OpenAttempt,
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


# Original: the initial CREATE is not retried on settlement rounds after a caught repair error.
def pending_attempt(db: Connection, state: State) -> bool:
    ended = isinstance(state.invocation, OpenAttempt) and state.invocation.title_ended
    return not ended and pending(db, state)


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1198-1234; changes: scoped initial CREATE.
def run_attempt(db: Connection, state: State) -> None:
    if pending_attempt(db, state):
        try:
            with state.suppressed(OperationalError, source="v0.23.1:hermes_state_schema.py:1198-1234"):
                db.execute(INDEX)
        except IntegrityError:
            state.extra.title_collision = True


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1198-1234; changes: staged title savepoint.
def run_retry(db: Connection, state: State) -> None:
    if not state.extra.title_collision:
        return
    state.extra.title_collision = False
    with state.suppressed(Error, source="v0.23.1:hermes_state_schema.py:1226-1234"):
        try:
            with sqlitex.savepoint(db):
                if repair := state.extra.title_repair:
                    repair(db)
                db.execute(INDEX)
        except Error:
            if isinstance(state.invocation, OpenAttempt):
                state.invocation.title_ended = True
            raise
