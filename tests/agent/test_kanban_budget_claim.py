"""The budget fallback can close only its own still-running Kanban attempt."""

import logging

import pytest

from agent.turn_finalizer import _record_kanban_budget_exhausted
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def board(tmp_path, monkeypatch):
    path = tmp_path / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(path))
    with kbc.connect_closing(path) as conn:
        yield conn


def _claim(board, monkeypatch, lane="ready", *, limit=2):
    tid = kb.create_task(board, title="Count", assignee="builder", max_retries=limit)
    claim = kb.claim_task(board, tid)
    if lane == "review":
        assert kb.request_review(
            board, tid, reviewer="checker", summary="24", expected_run_id=claim.current_run_id,
        )
        claim = kb.claim_review_task(board, tid)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(claim.current_run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", claim.claim_lock)
    return claim


def _exhaust(tid):
    _record_kanban_budget_exhausted(tid, 5, 5, logging.getLogger(__name__))


def _snapshot(board, tid):
    return kb.get_task(board, tid), kb.list_runs(board, tid), kb.list_events(board, tid)


@pytest.mark.parametrize("lane", ["ready", "review"])
def test_budget_callback_after_completion_never_emits_a_timeout(board, monkeypatch, lane):
    claim = _claim(board, monkeypatch, lane)
    assert kb.complete_task(board, claim.id, summary="24", expected_run_id=claim.current_run_id)
    before = _snapshot(board, claim.id)
    _exhaust(claim.id)
    assert _snapshot(board, claim.id) == before


@pytest.mark.parametrize("lane", ["ready", "review"])
@pytest.mark.parametrize("limit", [1, 2])
def test_budget_exhaustion_charges_a_live_run_exactly_once(board, monkeypatch, lane, limit):
    claim = _claim(board, monkeypatch, lane, limit=limit)
    _exhaust(claim.id)
    task, runs, events = _snapshot(board, claim.id)
    assert task.status == ("blocked" if limit == 1 else lane)
    assert task.current_run_id is None
    assert task.consecutive_failures == 1
    assert events[-1].kind == ("gave_up" if limit == 1 else "timed_out")
    assert events[-1].run_id == claim.current_run_id
    assert kb.get_run(board, claim.current_run_id).outcome == events[-1].kind
    _exhaust(claim.id)
    assert _snapshot(board, claim.id) == (task, runs, events)


def test_old_timeout_cannot_close_replacement_even_when_lock_reused(board, monkeypatch):
    old = _claim(board, monkeypatch)
    assert kb.reclaim_task(board, old.id)
    fresh = kb.claim_task(board, old.id, claimer=old.claim_lock)
    assert fresh.current_run_id != old.current_run_id
    before = _snapshot(board, old.id)
    _exhaust(old.id)
    assert _snapshot(board, old.id) == before


@pytest.mark.parametrize("name, value", [
    ("HERMES_KANBAN_RUN_ID", None),
    ("HERMES_KANBAN_RUN_ID", "bad"),
    ("HERMES_KANBAN_CLAIM_LOCK", None),
    ("HERMES_KANBAN_CLAIM_LOCK", ""),
    ("HERMES_KANBAN_CLAIM_LOCK", "other"),
])
def test_incomplete_or_wrong_ownership_cannot_time_out_a_card(board, monkeypatch, name, value):
    claim = _claim(board, monkeypatch)
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    before = _snapshot(board, claim.id)
    _exhaust(claim.id)
    assert _snapshot(board, claim.id) == before


@pytest.mark.parametrize("table", ["tasks", "task_runs"])
def test_expired_claim_is_left_for_dispatcher_reconciliation(board, monkeypatch, table):
    claim = _claim(board, monkeypatch)
    with kb.write_txn(board):
        if table == "tasks":
            board.execute("UPDATE tasks SET claim_expires = 0 WHERE id = ?", (claim.id,))
        else:
            board.execute("UPDATE task_runs SET claim_expires = 0 WHERE id = ?", (claim.current_run_id,))
    before = _snapshot(board, claim.id)
    _exhaust(claim.id)
    assert _snapshot(board, claim.id) == before
