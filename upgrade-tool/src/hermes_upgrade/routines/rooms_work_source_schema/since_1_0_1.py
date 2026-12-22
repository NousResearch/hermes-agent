from sqlite3 import Connection, Error

from hermes_upgrade.passes import room_work_memory as work
from hermes_upgrade.passes.room_work_memory import State

SINCE = "1.0.1"
ROUTINE = "rooms-work-source-schema"
TABLES = (work.SOURCE_TABLE,)


# Original: tables, producer layout, the source-only budget body and the IF NOT EXISTS guards.
def pending(db: Connection, state: State) -> bool:
    if not state.extra.admitted:
        return state.extra.unreadable
    try:
        return (not work.table_exists(db, work.INVALID_TABLE) or not work.table_exists(db, work.SOURCE_TABLE)
                or work.legacy(db, work.SOURCE_TABLE) or work.stale_budgets(db, TABLES)
                or any(work.trigger_due(db, t) for t in work.guards(TABLES, final=True)))
    except Error:
        return True


# v1.0.1:persistence/sqlite/gateway/_hosted_work.py:45-55,59-156,349-375.
# Original: one caught final initializer shared by both slots.
def run(db: Connection, state: State) -> None:
    if state.extra.unreadable:
        state.stop(ROUTINE, f"{state.key}: cannot read hosted room work records")
    try:
        work.initialize_final(db, state)
    except (IndexError, RecursionError) as failure:
        work.stop(state, ROUTINE, failure)
