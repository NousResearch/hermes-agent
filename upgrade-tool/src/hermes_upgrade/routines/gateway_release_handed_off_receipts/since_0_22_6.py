"""Boot receipt release: per-row Platform lookup, target vocabulary since 0.22.6."""

from sqlite3 import Connection

from hermes_upgrade.passes.owner_boot_memory import State

from . import release

ROUTINE = release.ROUTINE
SINCE = "0.22.6"


# Original: use the same lane guard for the probe and the write.
def pending(db: Connection, state: State) -> bool:
    return release.pending(db, state, exact=False)


# Original: bind the tagged lane test to the shared atomic handoff.
def run(db: Connection, state: State) -> None:
    release.run(db, state, exact=False)
