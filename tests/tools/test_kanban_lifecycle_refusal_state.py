"""Refused kanban_heartbeat / kanban_block / kanban_complete name the card's real state.

A worker whose run was ended under it (an orchestrator blocked the card for
input, put it on hold, or reclaimed it) used to get "unknown id or not
running" / "unknown id or not in running/ready" back, so it retried, checked
its environment and re-read the whole card before finding out the card had
simply moved on. The refusal now says where the card is, that the worker's
run is over and what to do, and keeps "unknown task id" for ids that do not
exist.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture
def worker(monkeypatch, tmp_path):
    """A dispatcher worker on its own running card (task id + run id pinned)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="worker card", assignee="test-worker")
        kb.claim_task(conn, tid)
        run_id = kb._current_run_id(conn, tid)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    return tid, run_id


def _board():
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    return kb, kbc.connect()


def _error(out: str) -> str:
    d = json.loads(out)
    assert "error" in d, d
    return d["error"]


def test_heartbeat_after_needs_input_block_says_blocked_and_stop(worker):
    """The orchestrator blocks the card for input while the worker is mid-turn."""
    from tools import kanban_tools as kt
    tid, run_id = worker
    kb, conn = _board()
    try:
        assert kb.block_task(conn, tid, reason="need a decision", kind="needs_input")
    finally:
        conn.close()
    err = _error(kt._handle_heartbeat({"note": "still working"}))
    assert "unknown id" not in err
    assert "'blocked'" in err and "needs_input" in err
    assert f"your run {run_id} ended" in err and "outcome: blocked" in err
    assert "handoff notes" in err and "Do not retry kanban_heartbeat" in err


def test_block_after_reclaim_names_ready_and_ended_run(worker):
    from tools import kanban_tools as kt
    tid, run_id = worker
    kb, conn = _board()
    try:
        assert kb.reclaim_task(conn, tid, reason="operator reclaim", signal_fn=lambda *a: None)
        status = kb.get_task(conn, tid).status
    finally:
        conn.close()
    err = _error(kt._handle_block({"reason": "need input", "kind": "needs_input"}))
    assert "unknown id" not in err
    assert f"'{status}'" in err and f"your run {run_id}" in err
    assert "current run is none" in err and "Do not retry kanban_block" in err
    kb, conn = _board()
    try:
        assert kb.get_task(conn, tid).status == status  # refused call changed nothing
    finally:
        conn.close()


def test_complete_after_a_new_run_took_the_card(worker):
    from tools import kanban_tools as kt
    tid, run_id = worker
    kb, conn = _board()
    try:
        assert kb.reclaim_task(conn, tid, signal_fn=lambda *a: None)
        conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))
        conn.commit()
        assert kb.claim_task(conn, tid) is not None
        new_run = kb._current_run_id(conn, tid)
    finally:
        conn.close()
    assert new_run != run_id
    err = _error(kt._handle_complete({"summary": "done"}))
    assert "unknown id" not in err
    assert "'running'" in err and f"current run is {new_run}" in err
    assert f"your run {run_id}" in err and "Another run now owns the card" in err


def test_unknown_id_still_says_unknown(worker, monkeypatch):
    """An orchestrator (no worker env) naming a card that does not exist."""
    from tools import kanban_tools as kt
    monkeypatch.delenv("HERMES_KANBAN_TASK")
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    for handler, args in ((kt._handle_heartbeat, {}), (kt._handle_block, {"reason": "r"}),
                          (kt._handle_complete, {"summary": "s"})):
        err = _error(handler({"task_id": "t_doesnotexist", **args}))
        assert "unknown task id" in err, (handler.__name__, err)


def test_wrong_status_without_a_run_names_the_status(worker, monkeypatch):
    """No run of the caller is involved: the refusal names the status it needs."""
    from tools import kanban_tools as kt
    tid, _ = worker
    kb, conn = _board()
    try:
        assert kb.complete_task(conn, tid, summary="finished", force=True)
    finally:
        conn.close()
    monkeypatch.delenv("HERMES_KANBAN_TASK")
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    err = _error(kt._handle_heartbeat({"task_id": tid}))
    assert "unknown id" not in err
    assert "'done'" in err and "kanban_heartbeat needs a card in running" in err
