"""Atomic reviewer-to-implementer transition and escalation."""

from __future__ import annotations

import sqlite3
from typing import Optional

from . import stop as review_stop


def request_changes(
    conn: sqlite3.Connection, task_id: str, *, reason: str, expected_run_id: Optional[int] = None,
    defect_class: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    """Close an active reviewer run (claimed from ``review``) and hand the task
    back to the implementer from the latest ``review_requested`` event, parent
    gating reapplied unless the review lineage must stop. Returns ``(ok, implementer | reason)``."""
    from hermes_cli import kanban_db as kb

    reason = str(kb.redact_review_value(reason or "")).strip()
    if not reason:
        return False, "reason is required"

    with kb.write_txn(conn):
        task_row = conn.execute(
            "SELECT status, assignee, current_run_id FROM tasks WHERE id = ?", (task_id,),
        ).fetchone()
        if task_row is None:
            return False, "task not found"
        current_run_id = task_row["current_run_id"]
        if task_row["status"] != "running" or current_run_id is None:
            return False, "task is not in an active review run"
        if expected_run_id is not None and int(current_run_id) != int(expected_run_id):
            return False, "run_id mismatch"

        claimed_event = kb._latest_event(conn, task_id, "claimed", current_run_id)
        claimed_payload = kb._json_dict(kb._row_get(claimed_event, "payload"))
        if claimed_payload.get("source_status") != "review":
            return False, "active run was not claimed from review"

        requested_event = kb._latest_event(conn, task_id, "review_requested")
        if requested_event is None:
            return False, "no prior review_requested event"
        implementer = kb._nonblank_str(kb._json_dict(requested_event["payload"]).get("implementer"))
        if implementer is None:
            return False, "review handoff has no valid implementer provenance"
        reviewer = kb._canonical_assignee(kb._nonblank_str(task_row["assignee"]))

        if review_stop.held(conn, task_id, review=True):
            return False, review_stop.HELD
        defect = kb.redact_review_value(defect_class).strip() if kb._nonblank_str(defect_class) else reason
        stop = review_stop.stop_reason(conn, task_id, defect)
        new_status = "blocked" if stop else kb._landing_status_after_parents(conn, task_id)
        # consecutive_failures deliberately PRESERVED: a review transition is
        # not evidence the pathology cleared; only complete_task resets it.
        cur = conn.execute(
            """
            UPDATE tasks
               SET status = ?,
                   assignee = COALESCE(?, assignee),
                   claim_lock = NULL,
                   claim_expires = NULL,
                   worker_pid = NULL, worker_started_at = NULL
             WHERE id = ? AND status = 'running' AND current_run_id = ?
            """,
            (new_status, implementer, task_id, int(current_run_id)),
        )
        if cur.rowcount != 1:
            return False, "task changed during review handoff"
        run_id = kb._end_run(
            conn, task_id, outcome="changes_requested", status=new_status, summary=reason,
        )
        kb._append_event(
            conn,
            task_id,
            "changes_requested",
            {
                "reason": reason,
                "defect_class": defect,
                "implementer": implementer,
                "reviewer": reviewer,
                "status": new_status,
            },
            run_id=run_id,
        )
        if stop:
            conn.execute("UPDATE tasks SET block_kind = 'needs_input' WHERE id = ?", (task_id,))
            lineage = review_stop.root(conn, task_id)
            kb._append_event(conn, lineage, "review_stopped", {"card": task_id, "review_run": run_id})
            kb._append_event(conn, task_id, "blocked", {
                "kind": "needs_input", "reason": stop, "source_status": "ready", "defect_class": defect,
            }, run_id=run_id)
            blocked_task = kb.get_task(conn, task_id)
    if stop:
        kb._fire_task_hook("kanban_task_blocked", blocked_task, task_id, run_id, reason=stop)
    return True, implementer
