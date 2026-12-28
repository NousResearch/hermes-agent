"""Stop-nudge regressions against the real dispatcher-pinned board."""
from __future__ import annotations

import pytest

from agent.kanban_stop import build_kanban_stop_nudge


@pytest.fixture
def claimed_worker(monkeypatch, tmp_path):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID",
                "HERMES_KANBAN_CLAIM_LOCK", "HERMES_KANBAN_STOP_NUDGE",
                "HERMES_KANBAN_DB"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Review handoff", assignee="builder")
        task = kb.claim_task(conn, tid, claimer="builder:1")
        assert task is not None
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(task.current_run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", task.claim_lock)
    return task


def test_handed_off_worker_stops_after_successor_claim(claimed_worker, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    task = claimed_worker
    assert build_kanban_stop_nudge(messages=[]) is not None
    with kbc.connect_closing() as conn:
        assert kb.request_review(conn, task.id, summary="Ready", reviewer="reviewer",
                                 expected_run_id=task.current_run_id)
        assert build_kanban_stop_nudge(messages=[]) is None
        review = kb.claim_review_task(conn, task.id, claimer="reviewer:1")
        assert review is not None
        assert build_kanban_stop_nudge(messages=[]) is None
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(review.current_run_id))
        monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", review.claim_lock)
        assert build_kanban_stop_nudge(messages=[]) is not None
        assert kb.request_changes(conn, task.id, reason="Fix",
                                  expected_run_id=review.current_run_id)[0]
        assert build_kanban_stop_nudge(messages=[]) is None


def test_active_worker_ignores_failed_terminal_tool_and_respects_budget(claimed_worker):
    messages = [{"role": "tool", "name": "kanban_complete", "content": '{"ok":false}'}]
    assert build_kanban_stop_nudge(messages=messages) is not None
    assert build_kanban_stop_nudge(messages=messages, attempts=2) is None


@pytest.mark.parametrize("missing", ["HERMES_KANBAN_DB", "HERMES_KANBAN_CLAIM_LOCK"])
def test_worker_without_complete_claim_carrier_is_not_reentered(claimed_worker, monkeypatch, missing):
    monkeypatch.delenv(missing)
    assert build_kanban_stop_nudge(messages=[]) is None


def test_missing_pinned_board_never_initializes_board(claimed_worker, monkeypatch, tmp_path):
    missing = tmp_path / "missing.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(missing))
    assert build_kanban_stop_nudge(messages=[]) is None
    assert not missing.exists()


def test_explicit_foreign_task_never_nudged(claimed_worker):
    assert build_kanban_stop_nudge(messages=[], task_id="other-task") is None
