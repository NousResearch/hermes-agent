from sqlite3 import Connection

from hermes_upgrade.passes.board_open_memory import State, needs_rebuild, rebuild

from .since_0_20_1 import _REBUILD_SPECS as _PREVIOUS_SPECS

ROUTINE = "kanban-rebuild-drifted-ids"
SINCE = "0.21.1"

# Copied from hermes-agent v2026.9.7 hermes_cli/kanban_db_connect.py:980-1024;
# changes: reuse unchanged CREATEs.
_REBUILD_SPECS = {
    **_PREVIOUS_SPECS,
    "kanban_notify_subs": (
        "CREATE TABLE kanban_notify_subs ("
        " task_id TEXT NOT NULL, platform TEXT NOT NULL, chat_id TEXT NOT NULL,"
        " thread_id TEXT NOT NULL DEFAULT '', user_id TEXT, user_id_alt TEXT,"
        " chat_type TEXT,"
        " notifier_profile TEXT, delivery_mode TEXT NOT NULL DEFAULT 'notify',"
        " delivery_metadata TEXT, created_at INTEGER NOT NULL,"
        " last_event_id INTEGER NOT NULL DEFAULT 0,"
        " last_ping_event_id INTEGER NOT NULL DEFAULT 0,"
        " PRIMARY KEY (task_id, platform, chat_id, thread_id))",
        ("CREATE INDEX idx_notify_task ON kanban_notify_subs(task_id)",),
    ),
}


# Original: select this cell's exact rebuild definitions.
def pending(db: Connection, state: State) -> bool:
    return needs_rebuild(db, _REBUILD_SPECS)


# Original: select this cell's exact rebuild definitions.
def run(db: Connection, state: State) -> None:
    rebuild(db, state, _REBUILD_SPECS)
