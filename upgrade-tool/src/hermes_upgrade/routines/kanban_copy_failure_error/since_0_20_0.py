from sqlite3 import Connection

from hermes_upgrade.passes.board_open_memory import State, add, names

ROUTINE = "kanban-copy-failure-error"
SINCE = "0.20.0"


# Original: the release only attempts ADD on a present table at this point in the opener.
def pending(db: Connection, state: State) -> bool:
    cols = names(db, "tasks")
    return bool(cols) and "last_failure_error" not in cols


# split out one first-ADD slot.
# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2548-2555; changes: slot.
def run(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    if add(db, "tasks", "last_failure_error TEXT") and "last_spawn_error" in names(db, "tasks"):
        db.execute("UPDATE tasks SET last_failure_error = last_spawn_error")
