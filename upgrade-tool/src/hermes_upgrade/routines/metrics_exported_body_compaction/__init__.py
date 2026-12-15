import sqlite3

from hermes_upgrade.passes.api import PassState, Variant

ROUTINE = "metrics-exported-body-compaction"


# Original: the release only compacts bodies within live export and prune.
def pending(db: sqlite3.Connection, state: PassState[None]) -> bool:
    return False


# Original: fail closed if a no-write slot is erroneously selected.
def run(db: sqlite3.Connection, state: PassState[None]) -> None:
    raise AssertionError("metrics-exported-body-compaction is a no-write slot")


VARIANTS = (Variant(ROUTINE, "0.21.6", pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
