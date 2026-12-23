"""Preferred continuation without the worker guard (0.22.3 through 0.23.5)."""

from sqlite3 import Connection

from hermes_upgrade.passes.owner_boot_memory import State

from . import stamp

ROUTINE = stamp.ROUTINE
SINCE = "0.22.3"


# Copied from hermes-agent v0.22.3 hermes_state_compression.py:30-50; changes: see stamp.pending.
def pending(db: Connection, state: State) -> bool:
    return stamp.pending(db, state, worker_guard=False)


# Copied from hermes-agent v0.22.3 hermes_state_compression.py:226-238; changes: see stamp.run.
def run(db: Connection, state: State) -> None:
    stamp.run(db, state, worker_guard=False)
