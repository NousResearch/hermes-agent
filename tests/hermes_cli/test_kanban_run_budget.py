"""Regression tests for the persistent per-card failed-run budget."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _record_timeout(conn, task_id: str) -> bool:
    assert kb.claim_task(conn, task_id)
    return kbd._record_task_failure(
        conn,
        task_id,
        error="Iteration budget exhausted (180/180)",
        outcome="timed_out",
        release_claim=True,
        end_run=True,
    )


def test_failed_run_budget_survives_unblock_and_blocks_third_timeout(kanban_home):
    """A human unblock is a new attempt, not a fresh three-run budget."""
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="loop", assignee="coder", max_retries=3)

        assert not _record_timeout(conn, task_id)
        assert not _record_timeout(conn, task_id)
        assert kb.get_task(conn, task_id).status == "ready"

        assert kb.block_task(conn, task_id, reason="operator review", kind="needs_input")
        assert kb.unblock_task(conn, task_id)
        assert kb.get_task(conn, task_id).consecutive_failures == 2

        assert _record_timeout(conn, task_id)
        task = kb.get_task(conn, task_id)
        assert task.status == "blocked"
        assert task.last_failure_error == (
            "run budget exhausted (3 runs, no successful completion): "
            "Iteration budget exhausted (180/180)"
        )

        event = [e for e in kb.list_events(conn, task_id) if e.kind == "gave_up"][-1]
        assert event.payload["failures"] == 3


def test_five_exhaustions_block_on_the_third_not_the_fifth(kanban_home):
    """Acceptance criterion: a card with 5 exhaustions is blocked at the 3rd."""
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="exhaust", assignee="coder")

        assert not _record_timeout(conn, task_id)
        assert not _record_timeout(conn, task_id)
        assert kb.get_task(conn, task_id).status == "ready"

        assert _record_timeout(conn, task_id)
        assert kb.get_task(conn, task_id).status == "blocked"
        assert kb.get_task(conn, task_id).consecutive_failures == 3

        # The card is parked: no fourth run may start without an operator.
        assert kb.get_task(conn, task_id).status != "ready"


def test_run_budget_spans_timeout_and_crash(kanban_home):
    """One budget for terminal timeout and crash outcomes."""
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="mixed", assignee="coder")

        assert not _record_timeout(conn, task_id)

        assert kb.claim_task(conn, task_id)
        assert not kbd._record_task_failure(
            conn, task_id, "worker crashed", outcome="crashed",
            release_claim=True, end_run=True,
        )

        assert _record_timeout(conn, task_id)

        assert kb.get_task(conn, task_id).status == "blocked"
        assert kb.get_task(conn, task_id).consecutive_failures == 3


def test_default_budget_is_three_runs(kanban_home):
    """Cards without an explicit max_retries get the three-run budget."""
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="default", assignee="coder")

        assert not _record_timeout(conn, task_id)
        assert not _record_timeout(conn, task_id)
        assert _record_timeout(conn, task_id)
        assert kb.get_task(conn, task_id).status == "blocked"


def test_review_requested_resets_failed_run_budget(kanban_home):
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="handoff", assignee="coder", max_retries=3)

        assert not _record_timeout(conn, task_id)
        assert kb.claim_task(conn, task_id)
        assert kb.request_review(conn, task_id, summary="ready")

        task = kb.get_task(conn, task_id)
        assert task.status == "review"
        assert task.consecutive_failures == 0
