import sqlite3

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.metrics_latch_memory import State

ROUTINE = "metrics-daily-latch-keys"


# Original: the live caller, not an idle launch or an upgrade, selects one base and its day.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return False


# Original: make a forced eager open fail closed.
def run(db: sqlite3.Connection, state: State) -> None:
    raise AssertionError("metrics-daily-latch-keys is a no-write slot")


VARIANTS = (Variant(ROUTINE, "1.0.0", pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
