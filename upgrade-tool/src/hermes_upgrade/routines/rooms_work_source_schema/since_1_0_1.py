from sqlite3 import Connection, Error

from hermes_upgrade.passes import room_work_memory as work
from hermes_upgrade.passes.room_work_memory import State

SINCE = "1.0.1"
ROUTINE = "rooms-work-source-schema"
FAILURES = (Error, IndexError, RecursionError)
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


# The v2 -> v3 authority trigger and the invalid guards follow in rooms-work-authority-v3 (same group).
# Copied from hermes-agent v1.0.1 persistence/sqlite/gateway/_hosted_work.py:59-156; changes: source guards.
def run(db: Connection, state: State) -> None:
    if state.extra.unreadable:
        state.stop(ROUTINE, f"{state.key}: cannot read hosted room work records")
    if not state.extra.admitted:
        return
    try:
        db.execute(work.INVALID_DDL)
        work.migrate(db, work.SOURCE_TABLE, final=True)
        work.install(db, work.guards(TABLES, final=True))
    except FAILURES as failure:
        work.stop(state, ROUTINE, failure)
