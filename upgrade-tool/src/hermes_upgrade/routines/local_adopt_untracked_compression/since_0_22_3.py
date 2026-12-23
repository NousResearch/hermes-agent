"""All stored local policy keys; see adoption for trigger and readers."""

from sqlite3 import Connection

from hermes_upgrade.passes.owner_boot_memory import State, served

from . import adoption

ROUTINE = adoption.ROUTINE
SINCE = "0.22.3"
_RULES = adoption.Rules(selective=False, moved=False, typed=False, worker_guard=False)


# Original: read-only projection of this release's full write proof.
def pending(db: Connection, state: State) -> bool:
    return served(state) and adoption.scan(db, state, _RULES, write=False)


# Original: repeat the proof against the staged store, never reuse probe results.
def run(db: Connection, state: State) -> None:
    if served(state):
        adoption.scan(db, state, _RULES, write=True)
