"""Boot receipt release: exact label set, target vocabulary since 0.23.3."""

from sqlite3 import Connection

from hermes_upgrade.passes.owner_boot_memory import State

from . import release

ROUTINE = release.ROUTINE
SINCE = "0.23.3"


# Original: use the same lane guard for the probe and the write.
def pending(db: Connection, state: State) -> bool:
    return release.pending(db, state, exact=True)


# Original: bind the tagged lane test to the shared atomic handoff.
def run(db: Connection, state: State) -> None:
    release.run(db, state, exact=True)
