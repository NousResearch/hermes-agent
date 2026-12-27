#!/usr/bin/env python3
"""Reopen a done/archived Kanban card (ticket-style: "comment asks for something").

Usage: kanban_reopen.py <board> <task_id> [reason...]

`hermes kanban` has no reopen verb. This mirrors the dashboard's direct status
write (_set_status_direct in the Kanban dashboard plugin): status -> ready
(or todo when a parent is still open), a `status` event is recorded, dependent
children are demoted/re-gated via invalidate_descendants_for_parent_reopen,
and ready cards are recomputed so the dispatcher wakes a worker.

Run with the Hermes venv interpreter (hermes_cli must be importable):
    <hermes-venv>/python kanban_reopen.py <board> <task_id> "<reason>"

Extra Hermes roots for sys.path can be given via $HERMES_INSTALL_ROOT
(defaults tried: /opt/hermes, /opt/hermes-agent).
"""
import json
import os
import sqlite3
import sys
import time

for candidate in [os.environ.get("HERMES_INSTALL_ROOT"), "/opt/hermes", "/opt/hermes-agent"]:
    if candidate and os.path.isdir(candidate) and candidate not in sys.path:
        sys.path.insert(0, candidate)

from hermes_cli import kanban_db
from hermes_cli.kanban_db_connect import connect, write_txn


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: kanban_reopen.py <board> <task_id> [reason...]")
        return 2
    board, task_id = sys.argv[1], sys.argv[2]
    reason = " ".join(sys.argv[3:]).strip() or "reopened for a human comment"

    conn = connect(board=board)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None:
        print(f"{board}/{task_id}: task not found")
        return 1
    status = row["status"]
    if status not in ("done", "archived"):
        print(f"{board}/{task_id}: status is {status} — only done/archived cards can be reopened")
        return 1

    new_status = "ready" if kanban_db._parents_satisfied(conn, task_id) else "todo"
    result = {"terminations": []}
    with write_txn(conn):
        cur = conn.execute(
            "UPDATE tasks SET status = ?, claim_lock = NULL, claim_expires = NULL, worker_pid = NULL "
            "WHERE id = ? AND status IN ('done', 'archived')",
            (new_status, task_id),
        )
        if cur.rowcount != 1:
            print(f"{board}/{task_id}: status changed during reopen — retry")
            return 1
        conn.execute(
            "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?, NULL, 'status', ?, ?)",
            (
                task_id,
                json.dumps({"status": new_status, "requested_status": "ready", "reason": reason,
                            "actor": "kanban-activity-watch"}),
                int(time.time()),
            ),
        )
        result = kanban_db.invalidate_descendants_for_parent_reopen(
            conn, task_id, author="kanban-activity-watch"
        )
    for pid, claim_lock, started_at in result.get("terminations", []):
        try:
            kanban_db._terminate_reclaimed_worker(pid, claim_lock, started_at=started_at)
        except Exception:
            pass
    kanban_db.recompute_ready(conn)
    inval = result.get("invalidated", [])
    extra = f"; invalidated {len(inval)} child card(s)" if inval else ""
    print(f"{task_id}: reopened ({status} -> {new_status}){extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
