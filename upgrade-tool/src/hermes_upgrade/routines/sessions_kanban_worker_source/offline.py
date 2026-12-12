"""A live default spawn selects the dispatcher scope and board."""

from sqlite3 import Connection

from hermes_upgrade.passes.worker_retag_memory import State


# Original: the tagged default spawn decides the home and prefix after claim.
def pending(db: Connection, state: State) -> bool:
    return False


# Original: leave all source labels and receipts untouched.
def run(db: Connection, state: State) -> None:
    return None
