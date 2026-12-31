"""Retry decisions and evidence across consecutive Kanban claims."""

import json
from pathlib import Path

import pytest

from hermes_cli import kanban, kanban_db as kb, kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as dispatch


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    with kbc.connect_closing() as conn:
        yield conn


def test_raising_retry_limit_releases_only_budget_block_and_keeps_run_evidence(board):
    created = json.loads(kanban.run_slash("create bounded --max-retries 1 --max-iterations 3 --json"))
    tid = created["id"]
    first = kb.claim_task(board, tid)
    assert dispatch._record_task_failure(
        board, tid, "worker could not start", outcome="spawn_failed",
        release_claim=True, end_run=True, failure_limit=9,
    )
    assert kb.recompute_ready(board, failure_limit=9) == 0
    assert kb.get_task(board, tid).status == "blocked"
    kanban.run_slash(f"set-limits {tid} --max-retries 2")
    assert kb.recompute_ready(board, failure_limit=1) == 1
    kanban.run_slash(f"set-limits {tid} --max-iterations none")
    second = kb.claim_task(board, tid)
    assert second.max_retries == 2 and second.max_iterations is None
    assert "worker could not start" in kb.build_worker_context(board, tid)
    shown = json.loads(kanban.run_slash(f"show {tid} --json"))
    assert [(r["id"], r["max_iterations"]) for r in shown["runs"]] == [
        (first.current_run_id, 3), (second.current_run_id, None),
    ]
    assert dispatch._record_task_failure(
        board, tid, "second failure", outcome="spawn_failed", release_claim=True, end_run=True,
    )
    assert kb.get_task(board, tid).consecutive_failures == 2


def test_infrastructure_failure_preserves_the_retry_and_iteration_limits(board):
    tid = kb.create_task(board, title="retryable", max_retries=1, max_iterations=4)
    first = kb.claim_task(board, tid)
    assert not dispatch._record_task_failure(
        board, tid, "worker service unavailable", outcome="spawn_failed",
        release_claim=True, end_run=True, infrastructure=True,
    )
    second = kb.claim_task(board, tid)
    assert second.current_run_id != first.current_run_id
    assert second.consecutive_failures == 0
    assert kb.get_run(board, second.current_run_id).max_iterations == 4
