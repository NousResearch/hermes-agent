from sqlite3 import Connection

from hermes_upgrade.passes.board_open_memory import State, needs_rebuild, rebuild

from .since_0_21_1 import _REBUILD_SPECS as _PREVIOUS_SPECS

ROUTINE = "kanban-rebuild-drifted-ids"
SINCE = "0.21.4"

# Copied from hermes-agent v2026.9.21 hermes_cli/kanban_db_connect.py:1012-1056;
# changes: reuse unchanged CREATEs.
_REBUILD_SPECS = {
    **_PREVIOUS_SPECS,
    "task_runs": (
        "CREATE TABLE task_runs ("
        " id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " task_id TEXT NOT NULL, profile TEXT, step_key TEXT,"
        " status TEXT NOT NULL, claim_lock TEXT, claim_expires INTEGER,"
        " worker_pid INTEGER, worker_started_at INTEGER, max_runtime_seconds INTEGER,"
        " last_heartbeat_at INTEGER, started_at INTEGER NOT NULL,"
        " ended_at INTEGER, outcome TEXT, summary TEXT, metadata TEXT,"
        " error TEXT)",
        (
            "CREATE INDEX idx_runs_task ON task_runs(task_id, started_at)",
            "CREATE INDEX idx_runs_status ON task_runs(status)",
        ),
    ),
}


# Original: select this cell's exact rebuild definitions.
def pending(db: Connection, state: State) -> bool:
    return needs_rebuild(db, _REBUILD_SPECS)


# Original: select this cell's exact rebuild definitions.
def run(db: Connection, state: State) -> None:
    rebuild(db, state, _REBUILD_SPECS)
