"""A chat's continuation is never a row its subagent created (0.23.6 through 1.0.2).

The preferred step excludes an unadopted worker-created child below a non-worker parent
(v0.23.6:persistence/sqlite/conversation/_store/compression.py:31-58). Stamps an earlier release
already wrote across such an edge are not undone.
"""

from sqlite3 import Connection

from hermes_upgrade.passes.owner_boot_memory import State

from . import stamp

ROUTINE = stamp.ROUTINE
SINCE = "0.23.6"


# The step is persistence/sqlite/conversation/_store/compression.py:37-58 at that tag; see stamp.pending.
# Copied from hermes-agent v0.23.6 persistence/sqlite/conversation/_store/compression.py:31-36; changes: none.
def pending(db: Connection, state: State) -> bool:
    return stamp.pending(db, state, worker_guard=True)


# The writer is persistence/sqlite/conversation/_store/compression.py:206-218 at that tag; see stamp.run.
# Original: bind the guarded step to the shared stamp.
def run(db: Connection, state: State) -> None:
    stamp.run(db, state, worker_guard=True)
