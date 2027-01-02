"""Tests for bounded continuation when a Codex app-server tool turn ends without agentMessage."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.codex_runtime import (
    _CODEX_EMPTY_TOOL_TURN_CONTINUATION,
    run_codex_app_server_turn,
)
from agent.transports.codex_app_server_session import TurnResult


def _make_agent(session: MagicMock) -> SimpleNamespace:
    return SimpleNamespace(
        model="openai-codex/gpt-5.5",
        provider="openai-codex",
        requested_provider="openai-codex",
        base_url=None,
        api_key="",
        reasoning_config=None,
        session_id="sess-codex-cont",
        _session_db=None,
        _codex_session=session,
        _codex_session_model_provider=None,
        _cached_system_prompt="",
        ephemeral_system_prompt=None,
        context_compressor=None,
        valid_tool_names=set(),
        _skill_nudge_interval=0,
        _iters_since_skill=0,
        session_api_calls=0,
        session_input_tokens=0,
        session_output_tokens=0,
        session_cache_read_tokens=0,
        session_cache_write_tokens=0,
        session_reasoning_tokens=0,
        session_prompt_tokens=0,
        session_completion_tokens=0,
        session_total_tokens=0,
        session_estimated_cost_usd=0.0,
        _interrupt_requested=False,
        _interrupt_message=None,
        clear_interrupt=lambda: None,
    )


def test_tool_turn_without_agent_message_runs_one_continuation():
    first_turn = TurnResult(
        final_text="",
        projected_messages=[
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "TESTS_PASS"},
        ],
        tool_iterations=1,
        turn_id="turn-1",
        thread_id="thread-1",
        token_usage_last={"inputTokens": 120, "outputTokens": 15, "totalTokens": 135},
    )
    continuation_turn = TurnResult(
        final_text="All checks passed.",
        projected_messages=[
            {"role": "user", "content": _CODEX_EMPTY_TOOL_TURN_CONTINUATION},
            {"role": "assistant", "content": "All checks passed."},
        ],
        tool_iterations=0,
        turn_id="turn-2",
        thread_id="thread-1",
        submitted_user_text=_CODEX_EMPTY_TOOL_TURN_CONTINUATION,
        token_usage_last={"inputTokens": 140, "outputTokens": 10, "totalTokens": 150},
    )
    session = MagicMock()
    session.ensure_started.return_value = "thread-1"
    session.run_turn.side_effect = [first_turn, continuation_turn]
    agent = _make_agent(session)
    messages = [{"role": "user", "content": "Run tests"}]

    result = run_codex_app_server_turn(
        agent,
        user_message="Run tests",
        original_user_message="Run tests",
        messages=messages,
        effective_task_id="task-1",
    )

    assert session.run_turn.call_count == 2
    assert session.run_turn.call_args_list[1].kwargs["user_input"] == _CODEX_EMPTY_TOOL_TURN_CONTINUATION
    assert result["api_calls"] == 2
    assert result["completed"] is True
    assert result["final_response"] == "All checks passed."
    assert agent.session_api_calls == 2
    assert agent.session_total_tokens == 285
    assert agent.session_input_tokens == 260
    assert agent.session_output_tokens == 25
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert all(m.get("content") != _CODEX_EMPTY_TOOL_TURN_CONTINUATION for m in messages)


def test_continuation_preserves_first_turn_usage_when_summary_has_none():
    first_turn = TurnResult(
        final_text="",
        projected_messages=[
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "OK"},
        ],
        tool_iterations=1,
        turn_id="turn-1",
        thread_id="thread-1",
        token_usage_last={"inputTokens": 120, "outputTokens": 15, "totalTokens": 135},
    )
    continuation_turn = TurnResult(
        final_text="Done.",
        projected_messages=[{"role": "assistant", "content": "Done."}],
        tool_iterations=0,
        turn_id="turn-2",
        thread_id="thread-1",
        token_usage_last=None,
    )
    session = MagicMock()
    session.ensure_started.return_value = "thread-1"
    session.run_turn.side_effect = [first_turn, continuation_turn]
    agent = _make_agent(session)

    result = run_codex_app_server_turn(
        agent,
        user_message="Do work",
        original_user_message="Do work",
        messages=[{"role": "user", "content": "Do work"}],
        effective_task_id="task-1b",
    )

    assert result["api_calls"] == 2
    assert result["completed"] is True
    assert agent.session_api_calls == 2
    assert agent.session_total_tokens == 135
    assert agent.session_input_tokens == 120
    assert agent.session_output_tokens == 15


def test_continuation_does_not_loop_if_second_turn_is_also_empty():
    empty_tool = TurnResult(final_text="", tool_iterations=1, turn_id="t1", thread_id="th1")
    empty_cont = TurnResult(final_text="", tool_iterations=0, turn_id="t2", thread_id="th1")
    session = MagicMock()
    session.ensure_started.return_value = "th1"
    session.run_turn.side_effect = [empty_tool, empty_cont]
    agent = _make_agent(session)

    result = run_codex_app_server_turn(
        agent,
        user_message="Do work",
        original_user_message="Do work",
        messages=[{"role": "user", "content": "Do work"}],
        effective_task_id="task-2",
    )

    assert session.run_turn.call_count == 2
    assert result["api_calls"] == 2
    assert result["final_response"] == ""


@pytest.mark.parametrize(
    "turn",
    [
        TurnResult(final_text="Done", tool_iterations=2, turn_id="t1", thread_id="th1"),
        TurnResult(final_text="", tool_iterations=0, turn_id="t1", thread_id="th1"),
        TurnResult(final_text="", tool_iterations=1, interrupted=True, turn_id="t1", thread_id="th1"),
        TurnResult(final_text="", tool_iterations=1, error="failed", turn_id="t1", thread_id="th1"),
        TurnResult(final_text="", tool_iterations=1, should_retire=True, turn_id="t1", thread_id="th1"),
    ],
)
def test_no_continuation_when_not_eligible(turn):
    session = MagicMock()
    session.ensure_started.return_value = "th1"
    session.run_turn.return_value = turn
    agent = _make_agent(session)

    result = run_codex_app_server_turn(
        agent,
        user_message="Prompt",
        original_user_message="Prompt",
        messages=[{"role": "user", "content": "Prompt"}],
        effective_task_id="task-3",
    )

    assert session.run_turn.call_count == 1
    assert result["api_calls"] == 1


def test_continuation_error_preserves_first_turn_tool_work_and_retires_session():
    first_turn = TurnResult(
        final_text="",
        projected_messages=[
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "LINT_CLEAN"},
        ],
        tool_iterations=1,
        turn_id="t1",
        thread_id="th1",
    )
    session = MagicMock()
    session.ensure_started.return_value = "th1"
    session.run_turn.side_effect = [first_turn, RuntimeError("continuation socket closed")]
    agent = _make_agent(session)
    messages = [{"role": "user", "content": "Check lint"}]

    result = run_codex_app_server_turn(
        agent,
        user_message="Check lint",
        original_user_message="Check lint",
        messages=messages,
        effective_task_id="task-4",
    )

    assert session.run_turn.call_count == 2
    assert result["api_calls"] == 2
    assert result["completed"] is False
    assert result["partial"] is True
    assert result["error"] == "Codex summary continuation failed after tool execution."
    assert agent._codex_session is None
    assert [m["role"] for m in messages] == ["user", "assistant", "tool"]
