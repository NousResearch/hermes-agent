from sqlite3 import Connection, Error

from hermes_upgrade.lib.sqlitex import columns, index_exists, table_exists
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.room_existing_memory import State, schema_transaction

from . import ddl

SINCE = "0.21.0"
ROUTINE = "rooms-driver-schema"
TASK = "hosted_room_driver_tasks"
LEASE = "hosted_room_driver_leases"
INDEX = "idx_hosted_room_driver_tasks_status"

# Copied from hermes-agent v2026.8.31 gateway/hosted_room_driver.py:58-117; changes: wrapping.
TASK_COLUMNS = (
    "room_id", "task_id", "thread_id", "turn_id", "source_event_seq", "payload_json", "payload_digest",
    "status", "execution_generation", "cancel_generation", "run_gateway_id", "run_process_generation",
    "run_lease_generation", "cancel_id", "settlement_id", "settlement_status", "result_json", "created_at",
    "updated_at", "started_at", "terminal_at", "indeterminate_at",
)
LEASE_COLUMNS = frozenset({
    "room_id", "gateway_id", "authority_epoch", "process_generation", "lease_generation",
    "expires_at", "acquired_at", "updated_at", "released_at",
})


# Original: represent the tagged driver validation error without importing Hermes.
class DriverLayoutError(ValueError):
    pass


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/hosted_room_driver.py:166-177; changes: tuples.
def _validate(db: Connection) -> None:
    if columns(db, LEASE).keys() != LEASE_COLUMNS or columns(db, TASK).keys() != set(TASK_COLUMNS):
        raise DriverLayoutError("unsupported unpublished hosted-room driver schema")
    for table in (LEASE, TASK):
        if not any(row[2:5] == ("hosted_rooms", "room_id", "room_id")
                   for row in db.execute(f"PRAGMA foreign_key_list({table})")):
            raise DriverLayoutError(f"{table} is missing its hosted_rooms foreign key")


# Exact catalog names gate rebuild even though CREATE IF NOT EXISTS ignores case.
# Also v2026.8.31:gateway/hosted_room_driver.py:400-423 and v0.22.7:gateway/hosted_room_driver.py:273-309.
# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/hosted_room_driver.py:180-214; changes: helpers.
def _status(db: Connection) -> tuple[bool, bool]:
    tables = db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name IN (?, ?)", (LEASE, TASK))
    if {row[0] for row in tables} != {LEASE, TASK}:
        return False, False
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name=?", (INDEX,)).fetchone():
        return False, False
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (TASK,)).fetchone()
    sql = str(row[0] or "").lower() if row else ""
    return True, "'stopping'" in sql and "'deferred'" in sql


# Original: include failing readiness so the real opener boundary reports damage.
def pending(db: Connection, state: State) -> bool:
    if not state.extra.admitted:
        return state.extra.unreadable
    try:
        complete, current = _status(db)
        if complete:
            if not current:
                return True
        # Incomplete by exact name selects initialization, not migration. Only the
        # CREATE IF NOT EXISTS statements resolve names case-insensitively; once
        # those are no-ops and validation succeeds there is no more work.
        elif not (table_exists(db, LEASE) and table_exists(db, TASK) and index_exists(db, INDEX)):
            return True
        _validate(db)
    except (DriverLayoutError, Error):
        return True
    return False


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/hosted_room_driver.py:191-200; changes: bind SQL.
def _rebuild(db: Connection, task_sql: str, index_sql: str) -> None:
    db.execute(f"DROP INDEX IF EXISTS {INDEX}")
    db.execute(task_sql.format(table=f"{TASK}_next"))
    carried = ", ".join(TASK_COLUMNS)
    db.execute(f"INSERT INTO {TASK}_next ({carried}) SELECT {carried} FROM {TASK}")
    db.execute(f"DROP TABLE {TASK}")
    db.execute(f"ALTER TABLE {TASK}_next RENAME TO {TASK}")
    db.execute(index_sql.format(if_not_exists=""))


# From v0.23.3:persistence/sqlite/gateway/hosted_room_driver.py:203-226 validation is inside rebuild txn.
# Copied from hermes-agent v2026.8.31 gateway/hosted_room_driver.py:447-473; changes: staged SQLite.
def run(db: Connection, state: State) -> None:
    if state.extra.unreadable:
        state.stop(ROUTINE, f"{state.key}: cannot read hosted room driver schema")
    if not state.extra.admitted:
        return
    task, lease, index = ((ddl.TASK_FIRST, ddl.LEASE_FIRST, ddl.INDEX_FIRST) if state.target == "0.21.0"
                          else (ddl.TASK, ddl.LEASE, ddl.INDEX))
    try:
        complete, current = _status(db)
        if complete and current:
            _validate(db)
            return
        with schema_transaction(db):
            if complete:
                _rebuild(db, task, index)
                if since(state.target, "0.23.3"):
                    _validate(db)
            else:
                db.execute(lease)
                db.execute(task.format(table=TASK))
                _validate(db)
                db.execute(index.format(if_not_exists="IF NOT EXISTS "))
        if complete and not since(state.target, "0.23.3"):
            _validate(db)
    except (DriverLayoutError, Error) as failure:
        state.stop(ROUTINE, f"{state.key}: {TASK} / {LEASE}: {failure}")
