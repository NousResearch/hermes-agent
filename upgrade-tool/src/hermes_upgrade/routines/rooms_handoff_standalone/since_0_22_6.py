from sqlite3 import Connection

from hermes_upgrade.passes.room_handoff_memory import State, run
from hermes_upgrade.passes.room_handoff_memory import pending as pending

ROUTINE = "rooms-handoff-standalone"
SINCE = "0.22.6"


# Copied from hermes-agent v0.22.6 gateway/hosted_rooms_gateway_import.py:120-157; changes: staged SQLite.
def transfer(db: Connection, state: State, *, ready: bool = False) -> None:
    run(db, state, ready=ready, skip_claims=False,
        source="v0.22.6:gateway/hosted_rooms_gateway_import.py:155-158")
