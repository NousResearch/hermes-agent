from sqlite3 import Connection

from hermes_upgrade.passes.board_open_memory import State, names, write_txn

ROUTINE = "kanban-synthesize-running-run"
SINCE = "0.20.0"


# Original: test only the old representation that the release's SELECT matches.
def pending(db: Connection, state: State) -> bool:
    if not {"status", "current_run_id"} <= names(db, "tasks") or not names(db, "task_runs"):
        return False
    return (
        db.execute(
            "SELECT 1 FROM tasks WHERE status = 'running' AND current_run_id IS NULL LIMIT 1"
        ).fetchone()
        is not None
    )


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2737-2782; changes: Machine clock.
def run(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    with write_txn(db, state.home, state.key, state.machine):
        _synthesize(db, state)


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2742-2782; changes: tuple rows.
def _synthesize(db: Connection, state: State) -> None:
    inflight = db.execute(
        "SELECT id, assignee, claim_lock, claim_expires, worker_pid, "
        "       max_runtime_seconds, last_heartbeat_at, started_at "
        "FROM tasks WHERE status = 'running' AND current_run_id IS NULL"
    ).fetchall()
    for *fields, started in inflight:
        cur = db.execute(
            """INSERT INTO task_runs (
                   task_id, profile, status,
                   claim_lock, claim_expires, worker_pid,
                   max_runtime_seconds, last_heartbeat_at, started_at
               ) VALUES (?, ?, 'running', ?, ?, ?, ?, ?, ?)""",
            (*fields, started or int(state.machine.now().timestamp())),
        )
        upd = db.execute(
            "UPDATE tasks SET current_run_id = ? WHERE id = ? AND current_run_id IS NULL",
            (cur.lastrowid, fields[0]),
        )
        if upd.rowcount != 1:
            db.execute(
                "UPDATE task_runs SET status = 'reclaimed', outcome = 'reclaimed', ended_at = ? WHERE id = ?",
                (int(state.machine.now().timestamp()), cur.lastrowid),
            )
