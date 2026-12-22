from sqlite3 import Connection

from hermes_upgrade.passes.board_open_memory import State, add, names

ROUTINE = "kanban-notify-delivery-mode"
SINCE = "0.20.1"


# Original: the release only attempts ADD on a present table at this point in the opener.
def pending(db: Connection, state: State) -> bool:
    cols = names(db, "kanban_notify_subs")
    return bool(cols) and "delivery_mode" not in cols


# split out one first-ADD slot.
# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2674-2704; changes: slot.
def run(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    if add(db, "kanban_notify_subs", "delivery_mode TEXT NOT NULL DEFAULT 'notify'"):
        db.execute("UPDATE kanban_notify_subs SET delivery_mode = 'notify+wake' WHERE platform != 'tui'")
