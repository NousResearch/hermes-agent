"""No writes without the exact live transport, actor and request required by every tag."""

from sqlite3 import Connection

from hermes_upgrade.passes.native_adoption_memory import State


# Original: the live transport gate (v0.22.1:gateway/session_local_migration.py:64-69) cannot pass offline.
def pending(db: Connection, state: State) -> bool:
    return False


# Original: do not mint routes or receipts for a request the offline runner never received.
def run(db: Connection, state: State) -> None:
    return None
