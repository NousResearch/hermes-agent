from sqlite3 import Connection

from hermes_upgrade.passes.board_open_memory import State, names

ROUTINE = "kanban-event-kind-rename"
SINCE = "0.20.0"


# Original: read-only predicate checks exactly the release's three obsolete kind names.
def pending(db: Connection, state: State) -> bool:
    return (
        "kind" in names(db, "task_events")
        and db.execute(
            "SELECT 1 FROM task_events WHERE kind IN ('ready','priority','spawn_auto_blocked') LIMIT 1"
        ).fetchone()
        is not None
    )


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2788-2798; changes: isolate rename loop.
def run(db: Connection, state: State) -> None:
    for old, new in (("ready", "promoted"), ("priority", "reprioritized"), ("spawn_auto_blocked", "gave_up")):
        db.execute("UPDATE task_events SET kind = ? WHERE kind = ?", (new, old))
