"""A dispatcher-spawned kanban worker stops once the board has ended its own run.

Blocking, completing, archiving or reclaiming a card ends the worker's run on the board,
but the worker process is only signalled later by the dispatcher's terminal-worker reaper.
Until then the agent loop must not keep running tools on a card it no longer owns. An
orchestrator (no ``HERMES_KANBAN_TASK``) that blocks somebody else's card is unaffected.
"""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER

_WORKER_ENV = (
    "HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_DB", "HERMES_KANBAN_CLAIM_LOCK",
    "HERMES_KANBAN_STOP_NUDGE", "HERMES_KANBAN_GOAL_MODE", DELEGATED_CHILD_ENV_MARKER,
)


@pytest.fixture
def board(monkeypatch, tmp_path):
    """An isolated board with one claimed (``running``) card; the process is NOT a worker yet."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    for var in _WORKER_ENV:
        monkeypatch.delenv(var, raising=False)
    from pathlib import Path as _Path
    monkeypatch.setattr(_Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    tid = kb.create_task(conn, title="lane", assignee="test-worker")
    kb.claim_task(conn, tid)
    run_id = kb._current_run_id(conn, tid)
    try:
        yield SimpleNamespace(kb=kb, conn=conn, tid=tid, run_id=run_id, db=str(kb.kanban_db_path()))
    finally:
        conn.close()


def _become_worker(monkeypatch, b) -> None:
    """The pins the dispatcher gives every worker it spawns."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", b.tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(b.run_id))
    monkeypatch.setenv("HERMES_KANBAN_DB", b.db)


def _notice():
    from agent.kanban_stop import kanban_run_end_notice
    return kanban_run_end_notice()


# ── kanban_run_end_notice ─────────────────────────────────────────────────────


def test_live_run_keeps_running(board, monkeypatch):
    _become_worker(monkeypatch, board)
    assert _notice() is None


@pytest.mark.parametrize("kind", [None, "needs_input", "capability", "transient", "dependency"])
def test_block_by_someone_else_ends_the_workers_run(board, monkeypatch, kind):
    _become_worker(monkeypatch, board)
    # An orchestrator's block names no run id; every kind ends the worker's run.
    assert board.kb.block_task(board.conn, board.tid, reason="pause", kind=kind)

    notice = _notice()
    assert notice is not None
    assert f"run {board.run_id}" in notice and board.tid in notice
    assert "outcome: blocked" in notice


def test_a_worker_that_handed_off_itself_may_finish_its_turn(board, monkeypatch):
    """The reaper's grace period is for exactly this: only a handoff the worker made keeps it."""
    _become_worker(monkeypatch, board)
    from agent.kanban_stop import note_own_handoff
    from tools import kanban_tools as kt

    def tool_row(content):
        return {"role": "tool", "name": "kanban_block", "tool_call_id": "c1", "content": content}

    refused = tool_row(kt._handle_block({"reason": ""}))
    accepted = tool_row(kt._handle_block({"reason": "needs the requester's OK", "kind": "needs_input"}))
    assert json.loads(accepted["content"])["ok"] is True
    # A refused call handed nothing off: the run ended some other way.
    note_own_handoff([refused])
    notice = _notice()
    assert notice is not None and "task status is now 'blocked'" in notice
    note_own_handoff([accepted])
    assert _notice() is None
    # Another run of this process's card is not covered by it.
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(board.run_id + 1))
    from agent import kanban_stop
    assert kanban_stop._pinned_run() not in kanban_stop._own_handoffs


def test_completion_by_someone_else_ends_the_run(board, monkeypatch):
    _become_worker(monkeypatch, board)
    assert board.kb.complete_task(board.conn, board.tid, summary="done", force=True)
    notice = _notice()
    assert notice is not None and "outcome: completed" in notice


def test_orchestrator_and_delegate_children_are_not_gated(board, monkeypatch):
    assert board.kb.block_task(board.conn, board.tid, reason="pause", kind="needs_input")
    # No HERMES_KANBAN_TASK: an orchestrator session that blocked another card.
    assert _notice() is None
    # The worker's in-process delegate child does not own the card either.
    _become_worker(monkeypatch, board)
    from agent.delegation_context import delegated_child_context
    with delegated_child_context():
        assert _notice() is None
    assert _notice() is not None


def test_missing_or_unreadable_board_fails_open(board, monkeypatch, tmp_path):
    _become_worker(monkeypatch, board)
    assert board.kb.block_task(board.conn, board.tid, reason="pause", kind="needs_input")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "missing" / "kanban.db"))
    assert _notice() is None
    monkeypatch.setenv("HERMES_KANBAN_DB", board.db)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    assert _notice() is None


def test_stop_nudge_is_not_sent_once_the_run_was_ended_for_the_worker(board, monkeypatch):
    from agent.kanban_stop import build_kanban_stop_nudge

    _become_worker(monkeypatch, board)
    assert build_kanban_stop_nudge(messages=[]) is not None
    assert board.kb.block_task(board.conn, board.tid, reason="pause", kind="needs_input")
    # The card is not running any more: telling the worker to kanban_complete it is wrong.
    assert build_kanban_stop_nudge(messages=[]) is None


# ── the agent loop ────────────────────────────────────────────────────────────


def _tool_defs(*names: str) -> list[dict]:
    return [{"type": "function", "function": {
        "name": n, "description": f"{n} tool", "parameters": {"type": "object", "properties": {}}}}
        for n in names]


def _tool_call(name: str, call_id: str):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments="{}"))


def _response(*, content="", tool_calls=None, finish_reason="tool_calls"):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
                           model="test/model", usage=None)


def _make_agent(*tool_names: str):
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=_tool_defs(*tool_names)),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("hermes_cli.config.load_config", return_value={}),
        patch("hermes_cli.config.load_config_readonly", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        max_iterations=10, quiet_mode=True, skip_context_files=True,
                        skip_memory=True, platform="cli")
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


def _run(agent, board, dispatched: list, first: str = "terminal"):
    """Turn: *first* (during which the card is blocked) -> write_file -> text."""
    agent.client.chat.completions.create.side_effect = [
        _response(tool_calls=[_tool_call(first, f"c1_{uuid.uuid4().hex[:6]}")]),
        _response(tool_calls=[_tool_call("write_file", "c2_edit")]),
        _response(content="All done.", finish_reason="stop"),
    ]

    def dispatch(name, *_a, **_k):
        dispatched.append(name)
        if name == first:
            # Tools run on executor threads: the orchestrator's write uses its own connection.
            from hermes_cli import kanban_db_connect as kbc
            conn = kbc.connect()
            try:
                assert board.kb.block_task(conn, board.tid, reason="wait for the requester",
                                           kind="needs_input")
            finally:
                conn.close()
        return json.dumps({"ok": True})

    with (
        patch("tools.calls.handle_function_call", side_effect=dispatch),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        return agent.run_conversation("work kanban task")


def test_worker_runs_no_more_tools_after_its_card_is_blocked(board, monkeypatch):
    agent = _make_agent("terminal", "write_file")
    _become_worker(monkeypatch, board)
    dispatched: list = []

    result = _run(agent, board, dispatched)

    assert dispatched == ["terminal"], "a tool ran after the worker's run ended"
    assert result["turn_exit_reason"] == "kanban_run_ended"
    assert result["completed"] is True and result["failed"] is False
    assert f"run {board.run_id}" in result["final_response"]
    skipped = [m for m in result["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == "c2_edit"]
    assert len(skipped) == 1 and "Not run" in str(skipped[0]["content"])
    # The turn ended at the refused batch: no third model call.
    assert agent.client.chat.completions.create.call_count == 2


def test_worker_keeps_working_after_its_own_handoff(board, monkeypatch):
    agent = _make_agent("kanban_block", "write_file")
    _become_worker(monkeypatch, board)
    dispatched: list = []

    result = _run(agent, board, dispatched, first="kanban_block")

    assert dispatched == ["kanban_block", "write_file"]
    assert result["final_response"] == "All done."


def test_orchestrator_blocking_another_card_keeps_working(board, monkeypatch):
    agent = _make_agent("terminal", "write_file")
    dispatched: list = []

    result = _run(agent, board, dispatched)

    assert dispatched == ["terminal", "write_file"]
    assert result["final_response"] == "All done."
    assert result["turn_exit_reason"] != "kanban_run_ended"
