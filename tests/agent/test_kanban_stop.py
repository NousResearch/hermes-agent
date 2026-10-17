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
    for var in (
        "HERMES_KANBAN_TASK", "HERMES_KANBAN_STOP_NUDGE", "HERMES_KANBAN_DB",
        "HERMES_KANBAN_BOARD", "HERMES_KANBAN_RUN_ID",
    ):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch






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
    assert "protocol violation" in nudge.lower() or "protocol" in nudge.lower()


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


@pytest.mark.parametrize("tool_name", ["kanban_request_review", "kanban_request_changes"])
def test_review_handoff_tools_are_terminal(clear_kanban_env, tool_name):
    clear_kanban_env.setenv("HERMES_KANBAN_TASK", "t_abc")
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
    assert session_called_kanban_terminal(messages) is True
    assert build_kanban_stop_nudge(messages=messages) is None



def test_active_worker_run_still_gets_nudge(clear_kanban_env, tmp_path):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(db_path)
    try:
        task_id = kb.create_task(conn, title="active worker", assignee="argus")
        claimed = kb.claim_task(conn, task_id, claimer="argus:test")
        assert claimed is not None and claimed.current_run_id is not None
        clear_kanban_env.setenv("HERMES_KANBAN_DB", str(db_path))
        clear_kanban_env.setenv("HERMES_KANBAN_TASK", task_id)
        clear_kanban_env.setenv("HERMES_KANBAN_RUN_ID", str(claimed.current_run_id))

        nudge = build_kanban_stop_nudge(messages=[])
        assert nudge is not None
        assert "kanban_complete" in nudge
    finally:
        conn.close()



def test_review_handoff_suppresses_old_worker_after_reviewer_claim(
    clear_kanban_env, tmp_path,
):
    """The implementer's terminal run stays terminal after the reviewer claims the card."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(db_path)
    try:
        task_id = kb.create_task(conn, title="review handoff", assignee="argus")
        implementation = kb.claim_task(conn, task_id, claimer="argus:test")
        assert implementation is not None and implementation.current_run_id is not None
        implementation_run_id = implementation.current_run_id
        assert kb.request_review(
            conn,
            task_id,
            summary="implementation complete",
            reviewer="elon",
            expected_run_id=implementation_run_id,
        )
        reviewer = kb.claim_review_task(conn, task_id, claimer="elon:test")
        assert reviewer is not None and reviewer.current_run_id is not None
        assert reviewer.current_run_id != implementation_run_id

        clear_kanban_env.setenv("HERMES_KANBAN_DB", str(db_path))
        clear_kanban_env.setenv("HERMES_KANBAN_TASK", task_id)
        # Simulate the already-ended implementer process, not the reviewer.
        clear_kanban_env.setenv("HERMES_KANBAN_RUN_ID", str(implementation_run_id))

        assert build_kanban_stop_nudge(messages=[]) is None
        current = kb.get_task(conn, task_id)
        assert current is not None
        assert current.status == "running"
        assert current.current_run_id == reviewer.current_run_id
        old_run = conn.execute(
            "SELECT outcome FROM task_runs WHERE id = ? AND task_id = ?",
            (implementation_run_id, task_id),
        ).fetchone()
        assert old_run is not None and old_run["outcome"] == "review_requested"
    finally:
        conn.close()



# ── Integration: agent nudge + dispatcher bounded retry ──────────────
# These tests verify the two layers compose correctly: the agent-side
# nudge fires first (up to 2 attempts), and if the worker still exits
# without a terminal call, the dispatcher's bounded retry (streak of 3)
# handles it.  See also tests/hermes_cli/test_kanban_core_functionality.py
# for the dispatcher-side streak tests.




