"""Cards the unblock-loop breaker parked in triage (``block_loop_detected``) wait for a person.

Triage is also the input queue of the automatic sweeps. A sweep that takes such a card sends it back to
the worker that keeps blocking, so only an action that names the card may move it on.
"""

from __future__ import annotations

import sqlite3
from typing import Optional

from hermes_cli.kanban_constants import BLOCK_RECURRENCE_LIMIT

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
# ``blocked`` with ``held`` is the same escalation on a swarm's check, which never goes to triage.
_PARKED_KIND_SQL = """(
    SELECT kind FROM task_events
    WHERE task_id = tasks.id AND kind IN (
        'block_loop_detected', 'blocked', 'triage_escalation_recovered',
        'unblocked', 'status', 'promoted_manual', 'completed', 'review_requested',
        'decomposed', 'dependency_wait', 'reclaimed'
    ) AND CASE WHEN kind IN ('blocked', 'status', 'unblocked', 'decomposed', 'dependency_wait', 'reclaimed') THEN CASE
        WHEN payload IS NULL THEN kind = 'unblocked'
        WHEN NOT json_valid(payload) THEN 0
        WHEN json_type(payload) != 'object' THEN 0
        WHEN json_extract(payload, '$.automatic') = 1 THEN 0
        WHEN kind = 'blocked' THEN COALESCE(json_extract(payload, '$.held'), 0) = 1
        WHEN kind = 'status' THEN
            json_type(payload, '$.status') = 'text'
            AND COALESCE(json_extract(payload, '$.reason'), '') != 'ancestor_reopened'
        WHEN kind = 'decomposed' THEN COALESCE(json_array_length(payload, '$.child_ids'), 0) > 0
        WHEN kind = 'dependency_wait' THEN COALESCE(json_extract(payload, '$.kind'), '') = 'dependency'
        WHEN kind = 'reclaimed' THEN COALESCE(json_extract(payload, '$.manual'), 0) = 1
        ELSE json_type(payload, '$.deadline') IS NULL
    END ELSE 1 END
    ORDER BY id DESC LIMIT 1
)"""
_PARKED_STATUS = {"block_loop_detected": "triage", "blocked": "blocked"}
_LOOP_PARKED_SQL = f"COALESCE({_PARKED_KIND_SQL} IN ('block_loop_detected', 'blocked'), 0)"


def parked_status(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """The status a held card waits in for a person, or None: ``triage``, ``blocked`` for a swarm's check."""
    row = conn.execute(f"SELECT {_PARKED_KIND_SQL} AS kind FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return _PARKED_STATUS.get(row["kind"]) if row else None


def route_block(
    kind: Optional[str], reason: Optional[str], source_status: str, *,
    prev_kind: Optional[str], prev_recurrences: int, swarm_check: bool = False,
) -> tuple[str, str, str, tuple, dict]:
    """``(new_status, event_kind, set_sql, params, payload)`` for :func:`hermes_cli.kanban_db.block_task`.

    ``dependency`` never enters the human ``blocked`` bucket: it waits in
    ``todo`` for ``recompute_ready``, so a cron never sees a dependency-wait
    as something to "unblock". Callers that pass ``dependency`` with no
    incomplete parent are re-kinded to ``needs_input`` before this runs
    (see :func:`hermes_cli.kanban_db.block_task`). Every other kind counts unblock-loop
    recurrences: block_task only fires from running/ready (AFTER an unblock
    returned the task to the pool), so a stored ``block_kind`` equal to the
    incoming one means blocked -> unblocked -> re-block for the same cause
    (un-typed None compares equal to a prior un-typed block). At
    ``BLOCK_RECURRENCE_LIMIT`` the task routes to ``triage`` for a human. A swarm's
    check stays ``blocked`` (``held`` the same way): nothing can be specified or
    decomposed there, and the swarm's ways out act on a blocked card.
    """
    payload = {"reason": reason, "kind": kind, "source_status": source_status}
    if kind == "dependency":
        return "todo", "dependency_wait", "block_kind    = ?", (kind,), payload
    recurrences = prev_recurrences + 1 if prev_kind == kind else 1
    set_sql = "block_kind    = ?,\n                       block_recurrences = ?"
    payload = {"reason": reason, "kind": kind, "recurrences": recurrences, "source_status": source_status}
    if recurrences >= BLOCK_RECURRENCE_LIMIT:
        payload["limit"] = BLOCK_RECURRENCE_LIMIT
        if swarm_check:
            return "blocked", "blocked", set_sql, (kind, recurrences), {**payload, "held": True}
        return "triage", "block_loop_detected", set_sql, (kind, recurrences), payload
    return "blocked", "blocked", set_sql, (kind, recurrences), payload


def is_loop_parked(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether the most recent explicit lifecycle decision or outcome is an escalation.

    Shared by automatic selection and transactional promotion guards. Ordinary
    model-generated promotions cannot release it, including pre-fix history.
    Existing operator status moves, unblock and manual promote remain releases.
    """
    return parked_status(conn, task_id) is not None


def restore_loop_triage(conn: sqlite3.Connection, task_id: str, status: str) -> bool:
    """Reconcile leaked automatic landings inside the caller's write txn.

    Used before claims as well as promotion: a pre-fix writer may already have
    reached ready/review. Restore the targeted recovery surface without a run
    or release event. Historical, explicitly released escalations pass through.
    """
    parked = parked_status(conn, task_id)
    if parked is None:
        return False
    conn.execute(
        "UPDATE tasks SET status = ? WHERE id = ? AND status = ? AND claim_lock IS NULL", (parked, task_id, status),
    )
    return True


def release_loop_park(conn: sqlite3.Connection, task_id: str) -> None:
    """Record successful explicit recovery inside the caller's write transaction."""
    from hermes_cli.kanban_db import _append_event  # kanban_db imports this module while it loads

    if is_loop_parked(conn, task_id):
        conn.execute(
            "UPDATE tasks SET block_kind = NULL, block_recurrences = 0 WHERE id = ?", (task_id,),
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
