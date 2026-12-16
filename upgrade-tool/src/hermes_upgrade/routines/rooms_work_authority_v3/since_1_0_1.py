from sqlite3 import Connection, Error

from hermes_upgrade.passes import room_work_memory as work
from hermes_upgrade.passes.room_work_memory import State

SINCE = "1.0.1"
ROUTINE = "rooms-work-authority-v3"
V2 = "trg_work_authority_transition_v2"


# Original: v2 still present, v3 or an invalid-table guard missing.
def pending(db: Connection, state: State) -> bool:
    if not state.extra.admitted:
        return False
    try:
        v2 = db.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' AND name=?", (V2,)).fetchone()
        due = any(work.trigger_due(db, t) for t in (work.AUTHORITY_V3, *work.invalid_guards()))
        return v2 is not None or due
    except Error:
        return True


# Then the invalid-table guards (v1.0.1:...:204-210).
# Copied from hermes-agent v1.0.1 persistence/sqlite/gateway/_hosted_work.py:158-164; changes: list form.
def run(db: Connection, state: State) -> None:
    if not state.extra.admitted:
        return
    try:
        db.execute(f"DROP TRIGGER IF EXISTS {V2}")
        work.install(db, [work.AUTHORITY_V3, *work.invalid_guards()])
    except Error as failure:
        work.stop(state, ROUTINE, failure)
