"""kanban_create(initial_status='blocked', block_reason=..., block_kind=...).

A worker files a card for a human already parked, with the reason the board
shows. Before this, the reason was the literal ``initial_status`` and the
worker could not fix it: ``kanban_block`` is scoped to the worker's own task.
"""
from __future__ import annotations

import json

import pytest


@pytest.fixture
def worker_env(monkeypatch, tmp_path):
    """Isolated HERMES_HOME with a running task; returns the task id."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="worker-test", assignee="test-worker")
        kb.claim_task(conn, tid)
        run_id = kb._current_run_id(conn, tid)
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    return tid


def _blocked_events(task_id):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    conn = kbc.connect()
    try:
        return [e.payload for e in kb.list_events(conn, task_id) if e.kind == "blocked"], kb.get_task(conn, task_id)
    finally:
        conn.close()


REASON = "Approve the vendor invoice before Friday (reply yes or no)"


def test_create_blocked_with_reason_and_kind(worker_env):
    from tools import kanban_tools as kt
    out = json.loads(kt._handle_create({
        "title": "payments: probe", "assignee": "default",
        "initial_status": "blocked", "block_reason": REASON, "block_kind": "needs_input",
    }))
    assert out.get("ok") is not False, out
    events, task = _blocked_events(out["task_id"])
    assert task.status == "blocked"
    assert task.block_kind == "needs_input"
    assert len(events) == 1
    assert events[0]["reason"] == REASON
    assert events[0]["kind"] == "needs_input"
    assert events[0]["actor"] == "test-worker"


def test_create_blocked_without_reason_keeps_old_literal(worker_env):
    from tools import kanban_tools as kt
    out = json.loads(kt._handle_create({
        "title": "parked", "assignee": "default", "initial_status": "blocked",
    }))
    events, task = _blocked_events(out["task_id"])
    assert events == [{"reason": "initial_status", "status": "blocked", "actor": "test-worker"}]
    assert task.block_kind is None


def test_block_reason_without_blocked_status_is_refused(worker_env):
    from tools import kanban_tools as kt
    out = json.loads(kt._handle_create({
        "title": "x", "assignee": "default", "block_reason": REASON,
    }))
    assert "initial_status='blocked'" in json.dumps(out)
    assert "task_id" not in out


def test_dependency_kind_is_refused(worker_env):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    conn = kbc.connect()
    try:
        with pytest.raises(ValueError, match="block_kind"):
            kb.create_task(conn, title="x", initial_status="blocked", block_kind="dependency")
    finally:
        conn.close()


def test_block_reason_is_redacted(worker_env):
    from tools import kanban_tools as kt
    secret = "ghp_" + "A" * 40
    out = json.loads(kt._handle_create({
        "title": "x", "assignee": "default", "initial_status": "blocked",
        "block_reason": f"rotate {secret}",
    }))
    events, _ = _blocked_events(out["task_id"])
    assert secret not in events[0]["reason"]


def test_parked_card_stays_sticky_and_unblocks(worker_env):
    """A needs_input card from create behaves like one from kanban_block."""
    from tools import kanban_tools as kt
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    out = json.loads(kt._handle_create({
        "title": "x", "assignee": "default", "initial_status": "blocked",
        "block_reason": REASON, "block_kind": "needs_input",
    }))
    tid = out["task_id"]
    conn = kbc.connect()
    try:
        kb.recompute_ready(conn)
        assert kb.get_task(conn, tid).status == "blocked"
        assert kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
    finally:
        conn.close()


def test_worker_scope_unchanged_for_created_card(worker_env):
    """The fix is on create; kanban_block on another card stays refused."""
    from tools import kanban_tools as kt
    out = json.loads(kt._handle_create({
        "title": "x", "assignee": "default", "initial_status": "blocked", "block_reason": REASON,
    }))
    res = json.loads(kt._handle_block({"task_id": out["task_id"], "reason": "other"}))
    assert "error" in res
    events, _ = _blocked_events(out["task_id"])
    assert [e["reason"] for e in events] == [REASON]
