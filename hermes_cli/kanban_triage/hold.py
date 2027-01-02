"""Cards the unblock-loop breaker parked in triage (``block_loop_detected``) wait for a person.

Triage is also the input queue of the automatic sweeps. A sweep that takes such a card sends it back to
the worker that keeps blocking, so only an action that names the card may move it on.
"""

from __future__ import annotations

import sqlite3
from typing import Optional

HELD_REASON = "held for a person after repeated blocks; a person can specify, decompose or unblock it on its own"

# Automatic specified/decomposed/promoted events are NOT release decisions.
# Event ids, not second-resolution timestamps, order escalation and recovery.
# Synthetic status/unblocked writers mark automatic=true. For pre-marker
# history, ancestor_reopened status and deadline-bearing unblocked are also
# synthetic. Legacy status with a text status is an operator move (not just
# the dashboard's requested_status shape); absent/invalid status is ambiguous
# and retains the hold. SQL-NULL unblocked is the explicit CLI/API's original
# audit shape, as are object payloads without a deadline. Malformed/non-object
# payloads fail closed. Dedicated manual-promote/recovery events are releases
# independently of UI notification kinds. No schema migration is required.
# Boards from before the hold also carry cards that got further after the escalation:
# done, in review, a root with children, waiting on a parent the worker named, or
# requeued by hand. That newer outcome wins; a card merely gated by a link
# (dependency_wait without kind) or reclaimed by the dispatcher stays held.
_LOOP_PARKED_SQL = """COALESCE((
    SELECT kind FROM task_events
    WHERE task_id = tasks.id AND kind IN (
        'block_loop_detected', 'triage_escalation_recovered',
        'unblocked', 'status', 'promoted_manual', 'completed', 'review_requested',
        'decomposed', 'dependency_wait', 'reclaimed'
    ) AND CASE WHEN kind IN ('status', 'unblocked', 'decomposed', 'dependency_wait', 'reclaimed') THEN CASE
        WHEN payload IS NULL THEN kind = 'unblocked'
        WHEN NOT json_valid(payload) THEN 0
        WHEN json_type(payload) != 'object' THEN 0
        WHEN json_extract(payload, '$.automatic') = 1 THEN 0
        WHEN kind = 'status' THEN
            json_type(payload, '$.status') = 'text'
            AND COALESCE(json_extract(payload, '$.reason'), '') != 'ancestor_reopened'
        WHEN kind = 'decomposed' THEN COALESCE(json_array_length(payload, '$.child_ids'), 0) > 0
        WHEN kind = 'dependency_wait' THEN COALESCE(json_extract(payload, '$.kind'), '') = 'dependency'
        WHEN kind = 'reclaimed' THEN COALESCE(json_extract(payload, '$.manual'), 0) = 1
        ELSE json_type(payload, '$.deadline') IS NULL
    END ELSE 1 END
    ORDER BY id DESC LIMIT 1
) = 'block_loop_detected', 0)"""


def is_loop_parked(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether the most recent explicit lifecycle decision or outcome is an escalation.

    Shared by automatic selection and transactional promotion guards. Ordinary
    model-generated promotions cannot release it, including pre-fix history.
    Existing operator status moves, unblock and manual promote remain releases.
    """
    return conn.execute(
        "SELECT 1 FROM tasks WHERE id = ? AND " + _LOOP_PARKED_SQL, (task_id,),
    ).fetchone() is not None


def restore_loop_triage(conn: sqlite3.Connection, task_id: str, status: str) -> bool:
    """Reconcile leaked automatic landings inside the caller's write txn.

    Used before claims as well as promotion: a pre-fix writer may already have
    reached ready/review. Restore the targeted recovery surface without a run
    or release event. Historical, explicitly released escalations pass through.

    A card the new breaker just left ``blocked`` is excluded: its
    ``block_loop_detected`` event carries ``triage_requires: router_decision``,
    so triage routing is a router decision, never the reconcile's. Returning
    ``True`` without the UPDATE makes callers skip it -- ``recompute_ready``
    neither routes it to triage nor promotes it back to a working lane (the
    block -> recover -> respawn loop the breaker exists to stop).
    """
    if not is_loop_parked(conn, task_id):
        return False
    if status == "blocked":
        return True
    conn.execute(
        "UPDATE tasks SET status = 'triage' WHERE id = ? AND status = ? AND claim_lock IS NULL", (task_id, status),
    )
    return True


def release_loop_park(conn: sqlite3.Connection, task_id: str) -> None:
    """Record successful explicit recovery inside the caller's write transaction."""
    from hermes_cli.kanban_db import _append_event  # kanban_db imports this module while it loads

    if is_loop_parked(conn, task_id):
        conn.execute(
            "UPDATE tasks SET block_kind = NULL, block_reason = NULL, "
            "block_assignee = NULL, block_recurrences = 0 WHERE id = ?", (task_id,),
        )
        _append_event(conn, task_id, "triage_escalation_recovered", None)


def list_automatic_triage_ids(
    conn: sqlite3.Connection, *, tenant: Optional[str] = None, limit: int = -1,
) -> list[str]:
    """Filter before ordering/limiting so parked cards cannot starve fresh intake."""
    rows = conn.execute(
        f"SELECT id FROM tasks WHERE status = 'triage' AND NOT {_LOOP_PARKED_SQL} AND (? IS NULL OR tenant = ?) "
        "ORDER BY priority DESC, created_at ASC LIMIT ?", (tenant, tenant, limit),
    )
    return [row["id"] for row in rows]
