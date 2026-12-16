from sqlite3 import Connection

from hermes_upgrade.passes import room_policy_memory as policy
from hermes_upgrade.passes.room_existing_memory import State

from . import ddl

SINCE = "0.22.1"
ROUTINE = policy.ROUTINE
STATEMENTS = (*ddl.COMPACT, ddl.USER_THREAD)


# Copied from hermes-agent v0.22.1 gateway/hosted_room_policy_checkpoint.py:111-115; changes: name probe.
def pending(db: Connection, state: State) -> bool:
    return policy.pending(db, state, STATEMENTS, None)


# Copied from hermes-agent v0.22.1 gateway/hosted_room_policy_checkpoint.py:111-126; changes: staged SQLite.
def run(db: Connection, state: State) -> None:
    policy.run(db, state, STATEMENTS, None)
