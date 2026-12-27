"""Regression for #177332 — a late budget-exhausted wake must not book a timeout
onto whatever run is currently active on the same kanban task.

The worker pins its own run via ``HERMES_KANBAN_RUN_ID``; ``_record_task_failure``
now accepts ``expected_run_id`` and no-ops when that run is no longer the task's
active run, leaving a newer worker's claim and failure counter untouched.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def conn(tmp_path: Path):
    db = kbc.connect(tmp_path / "kanban.db")
    try:
        yield db
    finally:
        db.close()


def _claimed_review(conn):
    task_id = kb.create_task(conn, title="late wake", assignee="qa")
    implementation = kb.claim_task(conn, task_id, claimer="dev:test")
    assert implementation is not None
    old_run_id = implementation.current_run_id
    assert kb.request_review(
        conn,
        task_id,
        summary="ready for review",
        reviewer="qa",
        expected_run_id=old_run_id,
    )
    review = kb.claim_review_task(conn, task_id)
    assert review is not None
    return task_id, old_run_id, review.current_run_id


def test_stale_run_budget_exhaustion_is_not_booked_onto_active_run(conn):
    task_id, old_run_id, active_run_id = _claimed_review(conn)
    assert old_run_id != active_run_id

    blocked = kbd._record_task_failure(
        conn,
        task_id,
        "Iteration budget exhausted (60/60)",
        outcome="timed_out",
        failure_limit=2,
        expected_run_id=old_run_id,
        release_claim=True,
        end_run=True,
        event_payload_extra={"budget_used": 60, "budget_max": 60},
    )

    assert blocked is False
    task = kb.get_task(conn, task_id)
    assert task is not None
    assert task.status == "running"
    assert task.current_run_id == active_run_id
    assert task.claim_lock is not None
    assert task.consecutive_failures == 0
    runs = {run.id: run for run in kb.list_runs(conn, task_id)}
    assert runs[active_run_id].ended_at is None
    assert runs[active_run_id].outcome is None
    assert not [e for e in kb.list_events(conn, task_id) if e.kind == "timed_out"]


def test_matching_run_still_records_budget_exhaustion(conn):
    task_id = kb.create_task(conn, title="own run", assignee="dev")
    claimed = kb.claim_task(conn, task_id, claimer="dev:test")
    assert claimed is not None
    run_id = claimed.current_run_id

    blocked = kbd._record_task_failure(
        conn,
        task_id,
        "Iteration budget exhausted (60/60)",
        outcome="timed_out",
        failure_limit=2,
        expected_run_id=run_id,
        release_claim=True,
        end_run=True,
        event_payload_extra={"budget_used": 60, "budget_max": 60},
    )

    assert blocked is False
    task = kb.get_task(conn, task_id)
    assert task is not None
    assert task.status == "ready"
    assert task.current_run_id is None
    assert task.claim_lock is None
    assert task.consecutive_failures == 1
    run = next(r for r in kb.list_runs(conn, task_id) if r.id == run_id)
    assert run.outcome == "timed_out"
    assert run.ended_at is not None
    timed_out = [e for e in kb.list_events(conn, task_id) if e.kind == "timed_out"]
    assert len(timed_out) == 1 and timed_out[0].run_id == run_id
