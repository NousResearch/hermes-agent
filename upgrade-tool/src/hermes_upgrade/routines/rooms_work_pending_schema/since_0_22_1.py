from sqlite3 import Connection, Error

from hermes_upgrade.passes import room_work_memory as work
from hermes_upgrade.passes.room_work_memory import State

SINCE = "0.22.1"
ROUTINE = "rooms-work-pending-schema"
FAILURES = (Error, IndexError, RecursionError)
TABLES = (work.SOURCE_TABLE, work.PENDING_TABLE)


# Original: the pending table and layout, then every guard the 0.22.1 initializer installs.
def pending(db: Connection, state: State) -> bool:
    if not state.extra.admitted:
        return False
    try:
        triggers = [*work.guards(TABLES, final=False), *work.pending_guards(), *work.invalid_guards()]
        return (not work.table_exists(db, work.PENDING_TABLE) or work.legacy(db, work.PENDING_TABLE)
                or work.stale_budgets(db, TABLES) or any(work.trigger_due(db, t) for t in triggers))
    except Error:
        return True


# The guard order is the tagged one (v0.22.1:...storage.py:81-82,103-149,240-247).
# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:39-84; changes: pending half.
def run(db: Connection, state: State) -> None:
    if not state.extra.admitted:
        return
    try:
        work.migrate(db, work.PENDING_TABLE, final=False)
        work.install(db, [*work.guards(TABLES, final=False), *work.pending_guards(), *work.invalid_guards()])
    except FAILURES as failure:
        work.stop(state, ROUTINE, failure)
