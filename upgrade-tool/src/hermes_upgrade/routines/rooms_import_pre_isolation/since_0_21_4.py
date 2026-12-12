from sqlite3 import Connection

from hermes_upgrade.passes.room_open_memory import State, import_rooms

ROUTINE = "rooms-import-pre-isolation"
SINCE = "0.21.4"


# Original: probe the bound room opener without writes.
def pending(db: Connection, state: State) -> bool:
    return state.extra.import_pending


# Original: select the shared implementation for this membership cell.
def run(db: Connection, state: State) -> None:
    import_rooms(db, state, skip_claims=False)
