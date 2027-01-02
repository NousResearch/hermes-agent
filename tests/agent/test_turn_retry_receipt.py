"""A turn reports each retry episode once, with its final outcome: repaired, exhausted or stopped."""

import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import turn_retry_receipt
from agent.turn_interrupt_exit import interruptible_backoff_sleep
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_response, _mock_tool_call

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery

_THINKING = "Let me look that up."


def _run(agent, responses):
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent.client.chat.completions.create.side_effect = responses
    statuses = []
    agent.status_callback = lambda *a, **k: statuses.append(str(a[-1]) if a else "")
    with (
        patch("tools.calls.handle_function_call", return_value="search result"),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        return agent.run_conversation("search something"), statuses


def _tool(arguments):
    return _mock_response(content=_THINKING, finish_reason="tool_calls",
                          tool_calls=[_mock_tool_call(name="web_search", arguments=arguments)])


# Exhausted: three rounds of (two silent retries + one error-results round) = 9 attempts;
# 6 silent retries + the 9th unappended exhausted response = 7 thrown away.
@pytest.mark.parametrize("bad_rounds, resolution, attempts, discarded", [(2, "repaired", 2, 2), (50, "exhausted", 9, 7)])
def test_invalid_tool_json_receipt_survives_counter_resets(agent, bad_rounds, resolution, attempts, discarded):
    done = _mock_response(content="Done", finish_reason="stop")
    responses = [_tool("{'query': 'x'}")] * bad_rounds + [_tool('{"query": "x"}'), done]
    result, statuses = _run(agent, responses)

    (receipt,) = result["retry_receipts"]
    assert receipt["cause"] == "invalid_tool_args"
    assert receipt["resolution"] == resolution
    assert receipt["attempts"] == attempts
    # Only silent retries throw a response away; counts, never the text, ride the receipt.
    assert receipt["discarded_chars"] + receipt["delivered_chars"] == len(_THINKING) * discarded
    assert _THINKING not in repr(result["retry_receipts"])
    assert any(f"Retry {resolution}" in s for s in statuses)


def test_cancelled_provider_wait_is_stopped_with_time_waited(agent):
    agent._interrupt_requested = False
    threading.Timer(0.5, lambda: setattr(agent, "_interrupt_requested", True)).start()
    with turn_retry_receipt.turn_scope(agent), patch.object(agent, "_persist_session"):
        out = interruptible_backoff_sleep(
            agent, 30.0, None, messages=[{"role": "user", "content": "hi"}], conversation_history=[],
            api_call_count=1, abort_message="stop", interrupt_text="Operation interrupted.",
            activity_label="error retry backoff",
        )
        assert out["interrupted"] is True
        turn_retry_receipt.export(agent, out)
    (receipt,) = out["retry_receipts"]
    assert (receipt["cause"], receipt["resolution"], receipt["attempts"]) == ("provider_delay", "stopped", 1)
    assert 0.3 <= receipt["waited_s"] < 5


def test_receipts_belong_to_the_agent_whose_turn_runs():
    """Any agent shape books into its own turn (a SimpleNamespace takes no weakref); another agent,
    or the same agent outside its turn, books nothing."""
    turn_agent = SimpleNamespace(_emit_diagnostic_status=lambda _line: None)
    other = SimpleNamespace(_emit_diagnostic_status=lambda _line: None)
    with turn_retry_receipt.turn_scope(turn_agent):
        turn_retry_receipt.note_attempt(turn_agent, "invalid_tool_name")
        turn_retry_receipt.note_attempt(other, "invalid_tool_name")
        assert turn_retry_receipt.resolve(other, "invalid_tool_name", turn_retry_receipt.REPAIRED) is None
        result = {"completed": True}
        turn_retry_receipt.export(turn_agent, result)
    assert [(r["cause"], r["resolution"], r["attempts"]) for r in result["retry_receipts"]] == [
        ("invalid_tool_name", "repaired", 1)]
    turn_retry_receipt.note_attempt(turn_agent, "invalid_tool_name")
    outside = {"completed": True}
    turn_retry_receipt.export(turn_agent, outside)
    assert "retry_receipts" not in outside
