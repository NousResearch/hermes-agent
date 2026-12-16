from sqlite3 import Connection

from hermes_upgrade.passes import room_policy_memory as policy
from hermes_upgrade.passes.room_existing_memory import State

from . import ddl

SINCE = "0.21.0"
ROUTINE = policy.ROUTINE


# Original: the first tag spells the statements out; 0.21.1 onward compacts the same declarations.
def _statements(state: State) -> tuple[str, ...]:
    return ddl.FIRST if state.target == "0.21.0" else ddl.COMPACT


# Copied from hermes-agent v2026.9.7 gateway/hosted_room_policy_checkpoint.py:106-110; changes: name probe.
def pending(db: Connection, state: State) -> bool:
    return policy.pending(db, state, _statements(state), None)


# Copied from hermes-agent v2026.8.31 gateway/hosted_room_policy_checkpoint.py:43-134; changes: staged SQLite.
def run(db: Connection, state: State) -> None:
    policy.run(db, state, _statements(state), None)
