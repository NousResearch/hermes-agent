from sqlite3 import Connection

from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.room_handoff_memory import State, run
from hermes_upgrade.passes.room_handoff_memory import pending as pending

ROUTINE = "rooms-handoff-standalone"
SINCE = "0.23.0"


# v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29 adds the router claim exclusion.
# Copied from hermes-agent v1.0.2 gateway/hosted_rooms_gateway_import.py:89-121; changes: staged SQLite.
def transfer(db: Connection, state: State, *, ready: bool = False) -> None:
    source = (
        "v0.23.3:gateway/hosted_rooms_gateway_import.py:118-121"
        if since(state.target, "0.23.3")
        else "v0.23.0:gateway/hosted_rooms_gateway_import.py:155-158"
    )
    run(db, state, ready=ready, skip_claims=True, source=source,
        allow_missing_claim=since(state.target, "0.23.3"))
