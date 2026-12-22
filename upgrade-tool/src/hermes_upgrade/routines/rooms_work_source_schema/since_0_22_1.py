from sqlite3 import Connection, Error

from hermes_upgrade.passes import room_work_memory as work
from hermes_upgrade.passes.room_work_memory import State

SINCE = "0.22.1"
ROUTINE = "rooms-work-source-schema"
FAILURES = (Error, IndexError, RecursionError)


# Original: the invalid table, the source table and its producer layout (v0.22.1:...storage.py:34-55).
def pending(db: Connection, state: State) -> bool:
    if not state.extra.admitted:
        return state.extra.unreadable
    try:
        return (not work.table_exists(db, work.INVALID_TABLE) or not work.table_exists(db, work.SOURCE_TABLE)
                or work.legacy(db, work.SOURCE_TABLE))
    except Error:
        return True


# The pending table, every guard and the authority trigger follow in rooms-work-pending-schema, inside the
# same atomic group, exactly in the tagged statement order.
# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:30-84; changes: source half only.
def run(db: Connection, state: State) -> None:
    if state.extra.unreadable:
        state.stop(ROUTINE, f"{state.key}: cannot read hosted room work records")
    if not state.extra.admitted:
        return
    try:
        db.execute(work.INVALID_DDL)
        work.migrate(db, work.SOURCE_TABLE, final=False)
    except FAILURES as failure:
        work.stop(state, ROUTINE, failure)
