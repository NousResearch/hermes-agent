from sqlite3 import Connection

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.board_open_memory import State

ROUTINE = "kanban-non-heartbeat-index"
SINCE = "1.0.0"


# Original: read-only projection of the release's post-rebuild CREATE INDEX guard.
def pending(db: Connection, state: State) -> bool:
    return sqlitex.table_exists(db, "task_events") and not sqlitex.index_exists(
        db, "idx_events_non_heartbeat"
    )


# Copied from hermes-agent v1.0.0 hermes_cli/kanban_db_connect.py:1027-1029; changes: none.
def run(db: Connection, state: State) -> None:
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_events_non_heartbeat "
        "ON task_events(task_id, id) WHERE kind != 'heartbeat'"
    )
