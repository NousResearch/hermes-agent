from sqlite3 import Connection

from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.room_open_memory import State, open_pending, prepare, schema_current

ROUTINE = "rooms-reconcile-authority"
SINCE = "0.21.2"


# Original: probe the bound room opener without writes.
def pending(db: Connection, state: State) -> bool:
    return open_pending(state) or not schema_current(
        db, kind_index=False, owed_revokes=False
    )


# v2026.9.11:gateway/hosted_rooms.py:351-384 has no WHERE on the first backfill.
# Copied from hermes-agent v2026.9.21 gateway/hosted_rooms.py:360-384; changes: share invariant statements.
def run(db: Connection, state: State) -> None:
    prepare(db, state, backfill_where=since(state.target, "0.21.4"))
