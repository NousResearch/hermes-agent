"""Worker-initiated own-card handoff: ``reassign_from_worker``.

Split out of ``hermes_cli.kanban_db`` (FILE_LINES budget); origin-resident
helpers are reached late-bound via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import sqlite3
from typing import Optional


def reassign_from_worker(
    conn: sqlite3.Connection, task_id: str, profile: Optional[str], *,
    expected_run_id: Optional[int], reason: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    """Own-card handoff for a live worker run (e.g. a CLEAN review verdict -> qa).

    Mirrors :func:`hermes_cli.kanban_db.request_review`'s ownership semantics:
    requires ``status='running'`` + ``current_run_id == expected_run_id`` (CAS —
    a stale worker cannot hand off a card a successor owns), restores the card
    to its own lane via ``_retry_status_for_run`` (``review`` when the run was
    claimed from the review lane, else ``ready``), clears the claim, ends the
    run (``outcome='reassigned'``) and appends the standard ``assigned`` event
    the respawn guard reads as a real handoff. The failure streak resets with
    the assignee (assign_task semantics). Never touches block recurrence
    accounting — a handoff is not a block.
    """
    from hermes_cli import kanban_db as _kb

    # Blank/whitespace profiles are a missing profile, not a normalize() input.
    profile = _kb._canonical_assignee(profile.strip()) if profile and profile.strip() else None
    if not profile:
        return False, "profile is required"
    with _kb.write_txn(conn):
        trow = conn.execute(
            "SELECT assignee, status, current_run_id FROM tasks WHERE id = ?", (task_id,),
        ).fetchone()
        if trow is None:
            return False, "task not found"
        if trow["status"] != "running" or trow["current_run_id"] is None:
            return False, "task is not running under a live claim"
        if expected_run_id is None or int(expected_run_id) != int(trow["current_run_id"]):
            return False, "expected_run_id does not match the current run (stale worker?)"
        if profile == trow["assignee"]:
            return False, "task is already assigned to that profile"
        lane = _kb._retry_status_for_run(conn, task_id, int(trow["current_run_id"]))
        cur = conn.execute(
            "UPDATE tasks SET status = ?, assignee = ?, consecutive_failures = 0, "
            "last_failure_error = NULL, claim_lock = NULL, claim_expires = NULL, "
            "worker_pid = NULL "
            "WHERE id = ? AND status = 'running' AND current_run_id = ?",
            (lane, profile, task_id, int(trow["current_run_id"])),
        )
        if cur.rowcount != 1:
            return False, "claim changed under us; handoff aborted"
        run_id = _kb._end_or_synthesize_run(
            conn, task_id, outcome="reassigned", status=lane,
            summary=reason, synthesize=bool(reason), profile=trow["assignee"],
        )
        _kb._append_event(conn, task_id, "assigned", {
            "assignee": profile, "from": trow["assignee"], "reason": reason,
        }, run_id=run_id)
    # Observer fires AFTER commit so subscribers see durable state (assign_task).
    _kb.notify_task_updated(conn, task_id, ("assignee", "status"))
    return True, None
