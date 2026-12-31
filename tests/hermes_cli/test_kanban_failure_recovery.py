"""Retry decisions and evidence across consecutive Kanban claims."""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from hermes_cli import kanban, kanban_db as kb, kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as dispatch
from hermes_cli import kanban_db_workspace as workspace
from hermes_cli.profiles import create_profile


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


@pytest.mark.parametrize("failure_stage", ["workspace", "spawn"])
def test_delayed_dispatch_failure_keeps_replacement_claim(board, monkeypatch, failure_stage):
    create_profile("worker", no_alias=True, no_skills=True, seed_model=False)
    tid = kb.create_task(board, title="replaceable", assignee="worker", max_retries=1)
    claims = []

    def fail_after_replacement(task, *args, **kwargs):
        with kbc.connect_closing() as operator:
            assert kb.reclaim_task(operator, task.id)
            replacement = kb.claim_task(operator, task.id)
        claims.append((task, replacement))
        raise OSError("delayed failure")

    if failure_stage == "workspace":
        monkeypatch.setattr(workspace, "resolve_workspace", fail_after_replacement)
        result = dispatch.dispatch_once(board)
    else:
        result = dispatch.dispatch_once(board, spawn_fn=fail_after_replacement)

    [(original, replacement)] = claims
    assert replacement.current_run_id != original.current_run_id
    task = kb.get_task(board, tid)
    assert (task.status, task.current_run_id) == ("running", replacement.current_run_id)
    assert task.claim_lock == replacement.claim_lock
    assert task.consecutive_failures == 0
    assert task.last_failure_error is None
    assert kb.get_run(board, original.current_run_id).outcome == "reclaimed"
    assert kb.get_run(board, replacement.current_run_id).ended_at is None
    assert result.auto_blocked == []


@pytest.mark.parametrize("outcome", ["timed_out", "reclaimed", "crashed"])
def test_recovery_blocks_before_a_competing_claim_can_open(board, monkeypatch, outcome):
    tid = kb.create_task(board, title="recovery", max_runtime_seconds=1, max_retries=1)
    original = kb.claim_task(board, tid)
    run_id = original.current_run_id
    dispatch._set_worker_pid(board, tid, os.getpid())
    with kb.write_txn(board):
        board.execute("UPDATE task_runs SET started_at = ? WHERE id = ?", (int(time.time()) - 30, run_id))
        if outcome == "reclaimed":
            board.execute("UPDATE tasks SET claim_expires = ? WHERE id = ?", (int(time.time()) - 30, tid))
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")

    real_write_txn = kb.write_txn
    competing_claims = []

    @contextmanager
    def claim_after_reclaim_commit(conn, **kwargs):
        with real_write_txn(conn, **kwargs):
            yield conn
        if conn is board and not conn.in_transaction and not competing_claims:
            if kb.get_run(conn, run_id).outcome == outcome:
                with kbc.connect_closing() as contender:
                    competing_claims.append(kb.claim_task(contender, tid))

    monkeypatch.setattr(kb, "write_txn", claim_after_reclaim_commit)
    if outcome == "reclaimed":
        assert kb.release_stale_claims(board, signal_fn=lambda *_: None) == 1
    elif outcome == "crashed":
        assert dispatch.detect_crashed_workers(board) == [tid]
    else:
        assert dispatch.enforce_max_runtime(board, signal_fn=lambda *_: None) == [tid]

    assert competing_claims == [None]
    task = kb.get_task(board, tid)
    assert (task.status, task.current_run_id, task.consecutive_failures) == ("blocked", None, 1)
    assert task.claim_lock is None
    [run] = kb.list_runs(board, tid)
    assert (run.id, run.outcome) == (run_id, outcome)
    assert run.ended_at is not None
    assert [event.kind for event in kb.list_events(board, tid) if event.kind in {outcome, "gave_up"}] == [
        outcome, "gave_up",
    ]


@pytest.mark.parametrize(("failure_limit", "expected_status"), [(None, "ready"), (1, "blocked")])
def test_dispatch_crash_uses_explicit_failure_limit(board, tmp_path, monkeypatch, failure_limit, expected_status):
    (tmp_path / ".hermes" / "config.yaml").write_text("kanban:\n  failure_limit: 2\n", encoding="utf-8")
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    tid = kb.create_task(board, title="crash with dispatcher limit")
    original = kb.claim_task(board, tid)
    assert original.max_retries is None
    dispatch._set_worker_pid(board, tid, os.getpid())

    result = dispatch.dispatch_once(board, failure_limit=failure_limit, max_spawn=0)

    assert result.crashed == [tid]
    task = kb.get_task(board, tid)
    assert (task.status, task.current_run_id, task.consecutive_failures) == (expected_status, None, 1)
    assert task.claim_lock is None
    [run] = kb.list_runs(board, tid)
    assert (run.id, run.outcome) == (original.current_run_id, "crashed")
    assert run.ended_at is not None
    assert result.auto_blocked == ([tid] if expected_status == "blocked" else [])
