"""A worker that ran out of turns books that on its own run, under its dispatcher's limit (#177332).

The worker's real bookkeeping (``_record_kanban_budget_exhausted``) on a real board.
"""

from __future__ import annotations

import logging

import pytest

from agent.turn_finalizer import _record_kanban_budget_exhausted
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "kanban.db"))
    with kbc.connect_closing() as db:
        yield db


def _run_out_of_turns(monkeypatch, task_id, run_id):
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    _record_kanban_budget_exhausted(task_id, 60, 60, logging.getLogger(__name__))


def test_a_handed_over_card_keeps_its_next_run(conn, monkeypatch):
    task_id = kb.create_task(conn, title="late wake", assignee="dev")
    old_run = kb.claim_task(conn, task_id).current_run_id
    assert kb.request_review(conn, task_id, summary="ready", reviewer="qa", expected_run_id=old_run)

    _run_out_of_turns(monkeypatch, task_id, old_run)  # before the reviewer starts
    waiting = kb.get_task(conn, task_id)
    assert (waiting.status, waiting.consecutive_failures) == ("review", 0)

    review = kb.claim_review_task(conn, task_id)
    _run_out_of_turns(monkeypatch, task_id, old_run)  # and after
    task = kb.get_task(conn, task_id)
    assert (task.status, task.current_run_id, task.claim_lock) == ("running", review.current_run_id, review.claim_lock)
    assert task.consecutive_failures == 0
    assert {run.id: run.outcome for run in kb.list_runs(conn, task_id)} == {
        old_run: "review_requested", review.current_run_id: None}


def test_the_dispatchers_limit_decides_when_the_card_is_given_up(conn, monkeypatch):
    task_id = kb.create_task(conn, title="long card", assignee="dev")
    outcomes = []
    for _ in range(3):
        run_id = kb.claim_task(conn, task_id, failure_limit=3).current_run_id
        _run_out_of_turns(monkeypatch, task_id, run_id)
        outcomes.append((kb.list_runs(conn, task_id)[-1].outcome, kb.get_task(conn, task_id).status))
    assert outcomes == [("timed_out", "ready"), ("timed_out", "ready"), ("gave_up", "blocked")]
