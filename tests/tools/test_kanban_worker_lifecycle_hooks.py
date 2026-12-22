"""Worker lifecycle hooks in the kanban tool layer (t_1f90d09f F2/F3).

The handler wrapper observes worker lifecycle outcomes: a terminal board tool SUCCEEDING for
the worker's own card latches the turn closed (``agent/turn_iteration_prep.begin_iteration``
ends the conversation on it), and lifecycle calls refused while the board says the pinned run
was superseded are counted — the third consecutive one self-terminates the zombie interpreter.
Refusal text must be honest and must not name the CLI path the delegation fence forbids.
"""
import json

import pytest


@pytest.fixture
def worker_env(monkeypatch, tmp_path):
    """A claimed (running) card with a dispatcher-owned worker environment pinned to its run."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="worker work", assignee="test-worker")
        assert kb.claim_task(conn, tid) is not None
        run_id = kb._current_run_id(conn, tid)
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))

    import agent.kanban_stop as ks
    ks.reset_worker_stop_state()
    yield tid, run_id
    ks.reset_worker_stop_state()


def _supersede(tid, run_id):
    """The board moves on: a reclaim/successor now owns the card."""
    from hermes_cli import kanban_db_connect as kbc
    conn = kbc.connect()
    try:
        conn.execute("UPDATE tasks SET current_run_id = ? WHERE id = ?", (run_id + 1000, tid))
        conn.commit()
    finally:
        conn.close()


def test_terminal_tool_success_latches_the_worker_turn(worker_env):
    tid, _run_id = worker_env
    import agent.kanban_stop as ks
    from tools import kanban_tools as kt

    out = json.loads(kt._handle_complete({"task_id": tid, "summary": "shipped it"}))
    assert out.get("ok") is True
    assert ks.terminal_board_success_done(), (
        "a landed terminal tool must latch the turn closed (the 78-minute zombie)")


def test_non_terminal_success_does_not_latch(worker_env):
    tid, _run_id = worker_env
    import agent.kanban_stop as ks
    from tools import kanban_tools as kt

    out = json.loads(kt._handle_heartbeat({"task_id": tid, "note": "still working"}))
    assert out.get("ok") is True
    assert not ks.terminal_board_success_done()


def test_three_stale_run_refusals_self_terminate(worker_env, monkeypatch, caplog):
    tid, run_id = worker_env
    _supersede(tid, run_id)
    import logging

    import agent.kanban_stop as ks
    exits = []
    monkeypatch.setattr(ks.os, "_exit", lambda code: exits.append(code))
    from tools import kanban_tools as kt

    with caplog.at_level(logging.WARNING):
        out1 = json.loads(kt._handle_heartbeat({"task_id": tid}))
        assert out1.get("error")
        assert "superseded" in out1["error"], "F3: stale refusal must name the truth"
        assert "kanban_comment" in out1["error"], "F3: and the one honest recovery"
        assert exits == [], "first refusal warns only"
        assert kt._handle_heartbeat({"task_id": tid})
        assert exits == []
        assert kt._handle_heartbeat({"task_id": tid})
    assert exits == [1], "the third consecutive stale-run CAS refusal ends the zombie"
    assert any("zombie" in r.getMessage() for r in caplog.records), "loud, never a silent stall"


def test_fixable_refusals_are_not_stale_run_refusals(worker_env, monkeypatch):
    """Empty-summary/phantom-cards style refusals repeat on a still-owned run: they must not
    march the worker toward self-termination — only board-proven supersession counts."""
    tid, _run_id = worker_env
    import agent.kanban_stop as ks
    exits = []
    monkeypatch.setattr(ks.os, "_exit", lambda code: exits.append(code))
    from tools import kanban_tools as kt

    for _ in range(4):
        out = json.loads(kt._handle_complete({"task_id": tid, "result": None}))
        assert out.get("error") or out.get("ok")
    assert exits == [], "the run is still ours: no stale-run credit"


def test_unbound_worker_refusal_never_names_the_forbidden_cli_path(worker_env, monkeypatch):
    """F3: the fence makes CLI board mutation unreachable from a worker terminal, so kernel
    refusal text must stop pointing there."""
    tid, _run_id = worker_env
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    from tools import kanban_tools as kt

    out = json.loads(kt._handle_complete({"task_id": tid, "summary": "x"}))
    err = out.get("error", "")
    assert "kanban_comment" in err and "end your turn" in err
    assert "CLI" not in err and "expected_run_id" not in err
    assert "--force" not in err
