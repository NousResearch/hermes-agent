from sqlite3 import Connection

from hermes_upgrade.passes import room_policy_memory as policy
from hermes_upgrade.passes.room_existing_memory import State

from . import ddl

SINCE = "0.22.6"
ROUTINE = policy.ROUTINE
STATEMENTS = (ddl.CAPACITY, *ddl.COMPACT, ddl.USER_THREAD)


# Copied from hermes-agent v0.22.6 gateway/hosted_room_policy_checkpoint.py:116-132; changes: name probe.
def pending(db: Connection, state: State) -> bool:
    return policy.pending(db, state, STATEMENTS, ddl.UPSERT)


# Final form: v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:96-107,410-430.
# Copied from hermes-agent v0.22.6 gateway/hosted_room_policy_checkpoint.py:116-132; changes: constant budget.
def run(db: Connection, state: State) -> None:
    policy.run(db, state, STATEMENTS, ddl.UPSERT)
