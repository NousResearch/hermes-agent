"""An idle release start does not select a verification ledger."""

from sqlite3 import Connection

from hermes_upgrade.passes.verification_open_memory import State


# Original: the release only opens the ledger during a qualifying live operation.
def pending(db: Connection, state: State) -> bool:
    return False


# Original: constant-false pending makes this action unreachable; do not allow an eager opener.
def run(db: Connection, state: State) -> None:
    raise AssertionError("verification-schema is a no-write slot")
