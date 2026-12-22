"""Tests for the kanban worker turn-end stop guard."""

from __future__ import annotations

import pytest

from agent.kanban_stop import (
    build_kanban_stop_nudge,
    kanban_stop_nudge_enabled,
    session_called_kanban_terminal,
)


@pytest.fixture
def clear_kanban_env(monkeypatch):
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_STOP_NUDGE"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_worker_stop_nudge_is_not_the_user_request(clear_kanban_env):
    from types import SimpleNamespace

    from agent.conversation_compression import _ensure_compressed_has_user_turn
    from agent.turn_context import _previous_user_message_text
    from agent.turn_stop_gates import apply_stop_gates

    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_replay")
    ask = "Review the release checklist"
    history = [{"role": "user", "content": ask}]
    verdict = apply_stop_gates(
        SimpleNamespace(_interim_content_was_streamed=lambda _: False, _emit_diagnostic_status=lambda *a, **kw: None),
        {"role": "assistant", "content": "Done"}, final_response="Done", messages=history,
        conversation_history=[], pending_verification_response=None, pending_verification_response_previewed=False,
    )
    assert verdict.continue_turn and history[-1]["_kanban_stop_synthetic"]
    compressed = [{"role": "assistant", "content": "Progress"}]
    _ensure_compressed_has_user_turn(history, compressed)
    assert [m["content"] for m in compressed if m["role"] == "user"] == [ask]
    assert _previous_user_message_text(history) == ask
    # The same words pasted by a person are still their message.
    quoted = history[-1]["content"]
    assert _previous_user_message_text([{"role": "user", "content": quoted}]) == quoted


def test_env_can_disable(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    clear_kanban_env.setenv("HERMES_KANBAN_STOP_NUDGE", "0")
    assert kanban_stop_nudge_enabled() is False
    assert build_kanban_stop_nudge(messages=[]) is None


def test_nudge_disabled_inside_delegated_child(clear_kanban_env):
    from agent.delegation_context import delegated_child_context

    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_parent")

    assert kanban_stop_nudge_enabled() is True
    with delegated_child_context():
        assert kanban_stop_nudge_enabled() is False
        assert build_kanban_stop_nudge(messages=[]) is None
    assert kanban_stop_nudge_enabled() is True


def test_nudge_disabled_inside_non_dispatcher_context(clear_kanban_env):
    from agent.delegation_context import non_dispatcher_owned_context

    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_parent")

    assert kanban_stop_nudge_enabled() is True
    with non_dispatcher_owned_context():
        assert kanban_stop_nudge_enabled() is False
        assert build_kanban_stop_nudge(messages=[]) is None
    assert kanban_stop_nudge_enabled() is True


def test_nudge_when_no_terminal_tool(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_46be8aa5")
    messages = [
        {"role": "user", "content": "work kanban task"},
        {
            "role": "assistant",
            "content": "Let me write the comprehensive recipe.",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_heartbeat", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "name": "kanban_heartbeat", "tool_call_id": "1", "content": "ok"},
    ]
    nudge = build_kanban_stop_nudge(messages=messages, attempts=0)
    assert nudge is not None
    assert "kanban_complete" in nudge
    assert "kanban_block" in nudge
    assert "t_46be8aa5" in nudge


def test_no_nudge_after_kanban_complete(clear_kanban_env):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_complete", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "name": "kanban_complete", "tool_call_id": "1", "content": "done"},
    ]
    assert session_called_kanban_terminal(messages) is True
    assert build_kanban_stop_nudge(messages=messages) is None


# ── Integration: agent nudge + dispatcher bounded retry ──────────────
# These tests verify the two layers compose correctly: the agent-side
# nudge fires first (up to 2 attempts), and if the worker still exits
# without a terminal call, the dispatcher's bounded retry (streak of 3)
# handles it.  See also tests/hermes_cli/test_kanban_core_functionality.py
# for the dispatcher-side streak tests.


@pytest.mark.parametrize(
    "tool_name,who",
    [
        ("kanban_request_review", "build worker handing off for same-card review"),
        ("kanban_request_changes", "review agent sending the card back"),
        ("kanban_schedule", "worker parking the card on a timed wait"),
    ],
)
def test_no_nudge_after_handoff_tool(clear_kanban_env, tool_name, who):
    """Handoff tools end the worker's turn just like complete/block.

    Both move the card out of ``running``, and the worker is told to call
    them — hermes_cli/goals/kanban_loop.py's continuation/finalize prompts name
    ``kanban_request_review``; the force-loaded sdlc-review skill names
    ``kanban_request_changes``. Nudging afterwards asks a worker that did
    the right thing to close a card it must not close.
    """
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_handoff")
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "name": tool_name, "tool_call_id": "1", "content": "ok"},
    ]
    assert session_called_kanban_terminal(messages) is True, who
    assert build_kanban_stop_nudge(messages=messages) is None


def test_nudge_still_fires_for_non_terminal_kanban_tool(clear_kanban_env):
    """Widening the set must not swallow the case the guard exists for."""
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
    messages = [
        {
            "role": "assistant",
            "content": "Let me open the review next.",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "kanban_comment", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "name": "kanban_comment", "tool_call_id": "1", "content": "ok"},
    ]
    assert session_called_kanban_terminal(messages) is False
    nudge = build_kanban_stop_nudge(messages=messages)
    assert nudge is not None
    # The nudge offers every worker exit, not just close-out; a card that must go
    # through review must never be steered to ``kanban_complete`` alone.
    assert "kanban_request_review" in nudge and "kanban_block" in nudge


class _ExitRecorder:
    def __init__(self):
        self.codes = []

    def __call__(self, code):
        self.codes.append(code)


def _worker_env(monkeypatch, task_id="t_zombie"):
    """Dispatcher-owned worker context for the owned-task gates."""
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    return task_id


def test_terminal_board_success_latches_for_owned_task_only(monkeypatch):
    import agent.kanban_stop as ks
    tid = _worker_env(monkeypatch)
    ks.reset_worker_stop_state()
    try:
        assert not ks.terminal_board_success_done()
        ks.note_terminal_board_success("t_other")
        assert not ks.terminal_board_success_done(), "another card's success must not latch"
        ks.note_terminal_board_success(tid)
        assert ks.terminal_board_success_done()
        ks.reset_worker_stop_state()
        assert not ks.terminal_board_success_done()
    finally:
        ks.reset_worker_stop_state()


def test_stale_run_refusals_self_terminate_at_the_bound(monkeypatch):
    """A worker whose run was superseded can never pass the CAS again: three consecutive
    stale-run refusals hard-exit the interpreter (the zombie's refusal trail on t_1f90d09f
    was 3x complete + 1x heartbeat before it stopped on its own 78 minutes later)."""
    import agent.kanban_stop as ks
    tid = _worker_env(monkeypatch)
    exits = _ExitRecorder()
    monkeypatch.setattr(ks.os, "_exit", exits)
    ks.reset_worker_stop_state()
    try:
        ks.note_stale_run_refusal("kanban_complete", tid, expected_run_id=7, current_run_id=9)
        ks.note_stale_run_refusal("kanban_heartbeat", tid, expected_run_id=7, current_run_id=9)
        assert exits.codes == [], "two refusals: warn, do not exit yet"
        ks.note_stale_run_refusal("kanban_complete", tid, expected_run_id=7, current_run_id=9)
        assert exits.codes == [1]
        # A success anywhere in the lifecycle resets the streak.
        ks.clear_stale_run_refusals()
        exits.codes.clear()
        ks.note_stale_run_refusal("kanban_complete", tid, expected_run_id=7, current_run_id=9)
        ks.note_stale_run_refusal("kanban_complete", tid, expected_run_id=7, current_run_id=9)
        assert exits.codes == [], "streak must restart after a clear"
    finally:
        ks.reset_worker_stop_state()


def test_lifecycle_hooks_are_inert_without_a_worker_context(monkeypatch):
    """Orchestrator/chat sessions carry the kanban toolset but own no card: no latch, no exit."""
    import agent.kanban_stop as ks
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    ks.reset_worker_stop_state()
    try:
        ks.note_terminal_board_success("t_any")
        assert not ks.terminal_board_success_done()
    finally:
        ks.reset_worker_stop_state()


def test_board_says_run_superseded_matches_the_board(tmp_path, monkeypatch):
    """The predicate reads the real board: an owned running run must NOT fire (the
    real-dispatcher contract after a successful kanban_complete), and the blocked/reclaimed
    shape — no run on the card while the interpreter pins one — MUST fire (the zombie class)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    from pathlib import Path as _P
    monkeypatch.setattr(_P, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="zombie shape", assignee="w")
        assert kb.claim_task(conn, tid) is not None
        run_id = kb._current_run_id(conn, tid)
    finally:
        conn.close()
    import agent.kanban_stop as ks
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    ks.reset_worker_stop_state()
    try:
        assert not ks.board_says_run_superseded(), "our run owns the card: never fire"
        conn = kbc.connect()
        try:
            conn.execute("UPDATE tasks SET current_run_id = NULL WHERE id = ?", (tid,))
            conn.commit()
        finally:
            conn.close()
        assert ks.board_says_run_superseded(), "board dropped the run: fire"
        # The contract half: the terminal state my own tools landed the card in (done/review)
        # is NOT supersession — the worker is entitled to compose its final answer.
        conn = kbc.connect()
        try:
            conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (tid,))
            conn.commit()
        finally:
            conn.close()
        assert not ks.board_says_run_superseded(), "own-success done window: never fire"
    finally:
        ks.reset_worker_stop_state()
