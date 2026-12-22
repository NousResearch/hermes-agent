from sqlite3 import Connection, Error

from hermes_upgrade.lib.sqlitex import table_exists
from hermes_upgrade.passes.room_existing_memory import State

from . import ddl

SINCE = "0.21.0"
ROUTINE = "rooms-replica-schema"
TABLES = ("hosted_room_replicas", "hosted_room_replica_events")


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/hosted_room_replicas.py:67-68; changes: gate.
def pending(db: Connection, state: State) -> bool:
    return state.extra.unreadable or (state.extra.admitted and not all(table_exists(db, t) for t in TABLES))


# Copied from hermes-agent v2026.8.31 gateway/hosted_room_replicas.py:62-89; changes: span DDL, report errors.
def run(db: Connection, state: State) -> None:
    if state.extra.unreadable:
        state.stop(ROUTINE, f"{state.key}: cannot read hosted room replica schema")
    if not pending(db, state):
        return
    statements = ddl.REPLICA_FIRST if state.target == "0.21.0" else ddl.REPLICA
    for table, sql in zip(TABLES, statements, strict=True):
        try:
            db.execute(sql)
        except Error as failure:
            state.stop(ROUTINE, f"{state.key}: {table}: {failure}")
