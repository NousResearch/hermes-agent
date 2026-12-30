"""Absolute per-task cap on worker runs (``max_worker_runs``), independent of the failure breaker.

A run is spent when it is claimed, before the worker spawns, so a crash in between never refunds
it. Rows recorded for a card nobody claimed (a person's block or review handoff) are not runs.

A card that spends its last run is held: only a person's unblock releases it, after the cap was
raised or cleared. A scheduled wake, a promotion or a dispatcher tick never does.
"""
from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, Optional

# Claimed runs keep their ``claim_lock`` after they end; synthesized history rows never had one.
WORKER_RUNS_USED_SQL = ("(SELECT COUNT(*) FROM task_runs WHERE task_id = tasks.id AND claim_lock IS NOT NULL) "
                        "AS worker_runs_used")


def validate_max_worker_runs(value):
    """NULL is unlimited; zero explicitly forbids further claims."""
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("max_worker_runs must be a non-negative integer or null (unlimited)")
    return value


def _state(conn: sqlite3.Connection, task_id: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        f"SELECT max_worker_runs, status, claim_lock, {WORKER_RUNS_USED_SQL} FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()


def _exhausted(row: sqlite3.Row) -> bool:
    return row["max_worker_runs"] is not None and row["worker_runs_used"] >= row["max_worker_runs"]


def pending_budget_hold(conn: sqlite3.Connection, task_id: str) -> Optional[dict]:
    """Payload of the newest exhaustion no person has released yet, else None.

    A scheduled wake writes ``unblocked`` with ``automatic: true``; that is not a release. Kept
    apart from ``blocked`` so an existing blocker and its reason survive when both apply.
    """
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'run_budget_exhausted' "
        "AND id > COALESCE((SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = 'unblocked' "
        "AND COALESCE(json_extract(payload, '$.automatic'), 0) = 0), 0) ORDER BY id DESC LIMIT 1",
        (task_id, task_id),
    ).fetchone()
    return json.loads(row["payload"]) if row else None


def release_refusal(conn: sqlite3.Connection, task_id: str, *, for_person: bool) -> Optional[str]:
    """Why the run budget keeps this card from being released, or None when it does not."""
    row = _state(conn, task_id)
    if row is None:
        return None
    if _exhausted(row):
        return (f"run budget used up: {row['worker_runs_used']} of {row['max_worker_runs']} worker runs; raise it with "
                f"`hermes kanban edit {task_id} --max-worker-runs N` or clear it with `--clear-max-worker-runs`, "
                "then unblock")
    if not for_person and pending_budget_hold(conn, task_id) is not None:
        return (f"held for a person after its run budget was used up; a person can release it with "
                f"`hermes kanban unblock {task_id}`")
    return None


def enforce_run_budget(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether the budget forbids a claim; parks a runnable card that must not run.

    Runs INSIDE the caller's transaction, at the common event write and again at the claim, so
    every path back to ``ready``/``review`` obeys it: rate limits, crashes, timeouts, stale claims,
    review, promotion and scheduled wakes. Never interrupts a running worker.
    """
    row = _state(conn, task_id)
    if row is None:
        return False
    hold = pending_budget_hold(conn, task_id)
    exhausted = _exhausted(row)
    if not exhausted and hold is None:
        return False
    if row["status"] not in ("ready", "review", "blocked") or row["claim_lock"] is not None:
        return True
    from hermes_cli import kanban_db as kb

    parking = row["status"] != "blocked"
    usage = {"max_worker_runs": row["max_worker_runs"], "worker_runs_used": row["worker_runs_used"]}
    record = exhausted and (hold is None or any(hold.get(key) != value for key, value in usage.items()))
    if not parking and not record:
        return True  # comments and ticks must not repeat the diagnostic
    if hold is not None:
        resume_status = hold.get("resume_status") or "ready"  # a scheduled detour forgets the review lane
    else:
        resume_status = row["status"] if parking else kb._resume_status_from_events(conn, task_id)
    if row["status"] == "review":
        resume_status = "review"
    if exhausted:
        reason = (f"run-budget-exhausted: {row['worker_runs_used']}/{row['max_worker_runs']} worker runs used; "
                  "raise or clear max_worker_runs, then unblock")
    else:
        reason = "run-budget-hold: the budget was raised or cleared; waiting for a person to unblock"
    if parking:
        conn.execute("UPDATE tasks SET status = 'blocked' WHERE id = ?", (task_id,))
    payload = json.dumps({"reason": reason, "sticky": True, "resume_status": resume_status, **usage})
    # Raw inserts: ``_append_event`` would call back into this function.
    for kind in (("run_budget_exhausted",) if record else ()) + (("blocked",) if parking else ()):
        conn.execute(
            "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
            (task_id, kind, payload, int(time.time())),
        )
    return True


def budget_edit_value(value: Any, clear: bool, unset: Any) -> tuple[bool, Any]:
    """``edit_task``'s budget arguments -> (is a budget edit, validated cap or None).

    Refused for a board worker, anything it starts and a scheduled job: none of them may grant runs."""
    if value is unset and not clear:
        return False, None
    from agent.delegation_context import owned_kanban_task
    from hermes_cli.kanban_triage.hold import acts_for_a_person

    if owned_kanban_task() or not acts_for_a_person():
        raise ValueError("max_worker_runs is set by a person; workers and scheduled jobs cannot change it")
    if clear and value is not unset:
        raise ValueError("pass max_worker_runs or clear_max_worker_runs, not both")
    return True, validate_max_worker_runs(None if clear else value)
