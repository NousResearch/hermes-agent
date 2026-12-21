"""The original guarded title index attempt and retry."""

from sqlite3 import Connection, Error, IntegrityError, OperationalError

from hermes_upgrade.passes.state_open_memory import State

from .since_0_21_6 import INDEX, pending

ROUTINE = "state-title-unique"
SINCE = "0.20.0"


# Copied from hermes-agent v2026.8.3 hermes_state_schema.py:937-945; changes: split collision branch.
def run_attempt(db: Connection, state: State) -> None:
    if pending(db, state):
        try:
            with state.suppressed(OperationalError, source="v2026.8.3:hermes_state_schema.py:967-968"):
                db.execute(INDEX)
        except IntegrityError:
            state.extra.title_collision = True


# Copied from hermes-agent v2026.8.3 hermes_state_schema.py:961-966; changes: split collision retry.
def run_retry(db: Connection, state: State) -> None:
    if state.extra.title_collision:
        state.extra.title_collision = False
        with state.suppressed(Error, source="v2026.8.3:hermes_state_schema.py:961-966"):
            db.execute(INDEX)
