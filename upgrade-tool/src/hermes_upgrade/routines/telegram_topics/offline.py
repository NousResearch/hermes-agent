"""Leave topic schema conversion to an enable, bind, or active feature read."""

from sqlite3 import Connection

from hermes_upgrade.passes.telegram_open_memory import State


# Original: a surviving table is not activation; see v1.0.2 routing.py:68-85,306-316,397.
def pending(db: Connection, state: State) -> bool:
    return False


# Original: do not expose old rows, install FK cascades, or stamp an idle store.
def run(db: Connection, state: State) -> None:
    return None
