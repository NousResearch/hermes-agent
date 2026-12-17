"""Tests for D4 execution-layer refusal of new actions during answer-only recovery continuation."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.answer_only_guard import answer_only_continuation_scope, is_answer_only_continuation
from agent.turn_tool_round import run_tool_round


def test_answer_only_scope_resets_cleanly_on_exit_and_exception():
    assert not is_answer_only_continuation()
    with answer_only_continuation_scope():
        assert is_answer_only_continuation()
    assert not is_answer_only_continuation()

    try:
        with answer_only_continuation_scope():
            assert is_answer_only_continuation()
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert not is_answer_only_continuation()


def test_run_tool_round_refuses_model_emitted_tool_calls_without_executing():
    execute_calls = MagicMock()
    flush_calls = MagicMock()
    diagnostics: list[str] = []
    agent = SimpleNamespace(
        quiet_mode=True,
        verbose_logging=False,
        session_id="sess-d4",
        valid_tool_names={"terminal"},
        _execute_tool_calls=execute_calls,
        _flush_messages_to_session_db=flush_calls,
        _emit_diagnostic_status=diagnostics.append,
    )
    tool_call = SimpleNamespace(
        id="call_repeat_1",
        function=SimpleNamespace(name="terminal", arguments='{"command":"echo duplicate >> out"}'),
    )
    assistant_message = SimpleNamespace(content=None, tool_calls=[tool_call])
    messages = [
        {"role": "user", "content": "append once"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"name": "terminal"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "APPENDED:M1"},
    ]
    before = list(messages)

    with answer_only_continuation_scope():
        verdict = run_tool_round(
            agent,
            assistant_message=assistant_message,
            finish_reason="tool_calls",
            messages=messages,
            conversation_history=[],
            api_call_count=1,
            effective_task_id="t1",
            user_message="append once",
            system_message="sys",
            active_system_prompt="sys",
            compression_attempts=0,
            max_compression_attempts=1,
            final_response="",
            failed=False,
            _turn_exit_reason="",
            truncated_tool_call_retries=0,
            current_turn_user_idx=0,
        )

    assert verdict.action == "break"
    assert verdict.failed is True
    assert verdict._turn_exit_reason == "answer_only_action_refused"
    assert "terminal" in verdict.final_response
    assert execute_calls.call_count == 0
    assert flush_calls.call_count == 0
    assert messages == before
    assert diagnostics and "terminal" in diagnostics[0]
