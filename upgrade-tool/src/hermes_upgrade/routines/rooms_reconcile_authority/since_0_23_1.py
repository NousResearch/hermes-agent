from sqlite3 import Connection

from hermes_upgrade.passes.room_open_memory import State, prepare, schema_current

ROUTINE = "rooms-reconcile-authority"
SINCE = "0.23.1"


# Original: probe the bound room opener without writes.
def pending(db: Connection, state: State) -> bool:
    return state.extra.unreadable or state.extra.import_pending or not schema_current(
        db, kind_index=True, owed_revokes=True
    )


# Original: select the shared implementation for this membership cell.
def run(db: Connection, state: State) -> None:
    prepare(db, state, kind_index=True, owed_revokes=True)
