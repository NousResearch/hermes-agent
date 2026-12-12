"""Only the requesting owning refresh can derive a current Git root."""

from sqlite3 import Connection

from hermes_upgrade.passes.project_roots_memory import State


# Original: the release computes the mapping from live Git during Projects refresh.
def pending(db: Connection, state: State) -> bool:
    return False


# Original: leave both historical roots and unresolved blanks untouched.
def run(db: Connection, state: State) -> None:
    return None
