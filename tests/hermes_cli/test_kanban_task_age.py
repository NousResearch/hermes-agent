"""Regression test for `kanban_db.task_age()` when start/creation timestamps are absent."""

from __future__ import annotations

from hermes_cli.kanban_db import Task, task_age


def test_kanban_task_age_handles_missing_start_and_created_timestamps() -> None:
    """`task_age` must return None rather than raising TypeError when only completed_at is set."""
    task = Task(
        id="t1",
        title="done",
        body=None,
        assignee=None,
        status="done",
        priority=0,
        created_by=None,
        created_at=None,
        started_at=None,
        completed_at=1_700_000_000,
        workspace_kind="none",
        workspace_path=None,
        claim_lock=None,
        claim_expires=None,
        tenant=None,
    )
    assert task_age(task) == {
        "created_age_seconds": None,
        "started_age_seconds": None,
        "time_to_complete_seconds": None,
    }
