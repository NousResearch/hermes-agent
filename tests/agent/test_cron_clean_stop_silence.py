"""A scheduled cron turn that completes cleanly with nothing to say is a silent success.

The provider ends the stream with ``finish_reason="stop"`` and no content/reasoning:
that is the monitoring job's intentional "nothing to report". The turn settles on the
existing ``[SILENT]`` no-reply marker, with no empty-response retries, no ``(empty)``
sentinel and no failure verdict. Interactive turns and abnormal empty replies (dropped
tool calls, reasoning-only completions) keep the existing recovery ladder.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import turn_empty_response as ter
from tests.agent import test_empty_response_recovery_persistence as _recovery
from tests.agent.test_empty_response_recovery_persistence import _response

real_loop = _recovery.real_loop


@pytest.fixture
def cron_loop(real_loop, monkeypatch):
    real_loop.agent.platform = "cron"
    monkeypatch.setattr("agent.turn_empty_response.interruptible_backoff_sleep", lambda *a, **k: None)
    return real_loop


def test_scheduled_cron_clean_stop_empty_reply_is_silent_success(cron_loop):
    result = cron_loop.run([_response() for _ in range(8)], "Check the disk and only report problems.")

    assert cron_loop.agent.client.chat.completions.create.call_count == 1
    assert result["final_response"] == "[SILENT]"
    assert result["completed"] is True
    assert result["failed"] is False
    assert result["turn_exit_reason"] == "text_response(finish_reason=stop)"
    assert "failure_reason" not in result
    assert "error" not in result
    # The transcript closes on the deliberate silence row, not on a bare user/tool tail.
    assert result["messages"][-1]["role"] == "assistant"
    assert result["messages"][-1]["content"] == "[SILENT]"


def test_scheduled_cron_tool_round_then_clean_stop_is_silent_success(cron_loop):
    result = cron_loop.run(
        [
            _response(finish_reason="tool_calls", tool_calls=[_recovery._write_file_call(cron_loop.ledger)]),
            _response(),
        ]
        + [_response() for _ in range(6)],
        "Record the check and stay quiet unless there is a problem.",
    )

    assert cron_loop.ledger.read_text() == "PAYMENT #1 SENT\n"
    assert cron_loop.agent.client.chat.completions.create.call_count == 2
    assert result["final_response"] == "[SILENT]"
    assert result["completed"] is True
    assert result["failed"] is False
    assert result["messages"][-1]["role"] == "assistant"
    assert result["messages"][-1]["content"] == "[SILENT]"


def test_interactive_clean_stop_empty_reply_still_retries(real_loop, monkeypatch):
    monkeypatch.setattr("agent.turn_empty_response.interruptible_backoff_sleep", lambda *a, **k: None)
    real_loop.agent.platform = "cli"

    result = real_loop.run([_response() for _ in range(8)], "What happened?")

    assert real_loop.agent.client.chat.completions.create.call_count > 1
    assert result["turn_exit_reason"] == "empty_response_exhausted"
    assert result["final_response"] != "[SILENT]"


def test_scheduled_cron_clean_stop_non_empty_reply_is_untouched(cron_loop):
    result = cron_loop.run([_response("Disk is 91% full.")], "Check the disk and only report problems.")

    assert cron_loop.agent.client.chat.completions.create.call_count == 1
    assert result["final_response"] == "Disk is 91% full."
    assert result["turn_exit_reason"] == "text_response(finish_reason=stop)"
    assert result["completed"] is True and result["failed"] is False


def test_cron_dropped_tool_call_empty_reply_keeps_the_retry_ladder(cron_loop):
    # finish_reason="tool_calls" with no payload is a dropped action, not "nothing to say".
    script = [_response(finish_reason="tool_calls") for _ in range(8)]

    result = cron_loop.run(script, "Check the queue and only report changes.")

    assert cron_loop.agent.client.chat.completions.create.call_count > 1
    assert result["turn_exit_reason"] == "empty_response_exhausted"
    assert result["final_response"] != "[SILENT]"


def test_cron_reasoning_only_stop_is_not_treated_as_deliberate_silence(cron_loop):
    # A thinking-only completion is not an empty reply: it keeps the completion reminder.
    script = [_response() for _ in range(8)]
    for response in script:
        response.choices[0].message.reasoning_content = "I checked the queue; nothing changed."
    result = cron_loop.run(script, "Check the queue and only report changes.")

    assert cron_loop.agent.client.chat.completions.create.call_count > 1
    assert result["final_response"] != "[SILENT]"


def _unit_agent():
    a = MagicMock()
    a.platform = "cron"
    a._interrupt_requested = False
    a.model = "test/model"
    a.provider = "test"
    a._current_streamed_assistant_text = ""
    a._has_content_after_think_block.return_value = False
    a._strip_think_blocks.side_effect = lambda t: t or ""
    a._last_content_with_tools = None
    a._thinking_prefill_retries = 0
    a._fallback_chain = None
    a._empty_content_retries = 0
    a._emit_diagnostic_status = MagicMock()
    a._buffer_diagnostic_status = MagicMock()
    a._flush_status_buffer = MagicMock()
    a._build_assistant_message = MagicMock(return_value={"role": "assistant", "content": ""})
    a._post_tool_empty_retried = False
    a._response_was_previewed = False
    return a


def _recover(agent, finish_reason, reasoning=None):
    message = SimpleNamespace(
        reasoning=reasoning, reasoning_content=None, reasoning_details=None, tool_calls=None,
    )
    return ter.recover_empty_response(
        agent, message, None, finish_reason, final_response="",
        messages=[{"role": "user", "content": "Check the disk and only report problems."}],
        api_messages=[], conversation_history=[], active_system_prompt="sys", api_call_count=1,
        turn_exit_reason=None, preflight_compression_blocked=False,
    )


def test_cron_clean_stop_verdict_is_a_break_on_the_silent_marker():
    agent = _unit_agent()

    verdict = _recover(agent, "stop")

    assert ter.CRON_SILENT_MARKER == "[SILENT]"
    assert verdict.action == "break"
    assert verdict.final_response == "[SILENT]"
    assert verdict.turn_exit_reason == "text_response(finish_reason=stop)"
    assert agent._empty_content_retries == 0
    agent._emit_diagnostic_status.assert_not_called()
    agent._buffer_diagnostic_status.assert_not_called()


def test_interactive_unit_clean_stop_still_schedules_an_empty_response_retry():
    agent = _unit_agent()
    agent.platform = "cli"

    verdict = _recover(agent, "stop")

    assert verdict.action == "continue"
    assert agent._empty_content_retries == 1
    assert verdict.final_response != "[SILENT]"


def test_cron_reasoning_only_stop_keeps_the_thinking_completion_reminder():
    agent = _unit_agent()

    verdict = _recover(agent, "stop", reasoning="checking...")

    assert verdict.action == "continue"
    assert agent._thinking_prefill_retries == 1
    assert verdict.final_response is None


@pytest.mark.parametrize("finish_reason", ["tool_calls", "length", "content_filter", "error"])
def test_cron_abnormal_stop_reason_never_takes_the_silent_exit(finish_reason):
    agent = _unit_agent()

    verdict = _recover(agent, finish_reason)

    assert verdict.action != "break" or verdict.final_response != "[SILENT]"
    assert agent._empty_content_retries == 1
