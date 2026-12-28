"""Grok on xAI: the one request that answers an action-stall nudge forces a tool call."""

import pytest

from agent.action_stall import is_action_stall_retry
from session_rules.turns import _CODEX_ACK_CONTINUATION_NUDGE
from tests.agent.test_run_agent_codex_responses import (
    _build_agent, _build_xai_oauth_agent, _codex_message_response, _codex_tool_call_response,
)

ASK = {"role": "user", "content": "Inspect the repo."}
ACK = {"role": "assistant", "content": "I'll inspect the repo now."}
NUDGE = {"role": "user", "content": _CODEX_ACK_CONTINUATION_NUDGE}
CALL = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]}
RESULT = {"role": "tool", "tool_call_id": "call_1", "name": "terminal", "content": "ok"}


@pytest.mark.parametrize("messages, expected", [
    ([ASK, ACK, NUDGE], True),
    ([ASK, ACK, {"role": "user", "content": [{"type": "text", "text": _CODEX_ACK_CONTINUATION_NUDGE}]}], True),
    ([ASK, ACK, {"role": "user", "content": "continue please"}], False),
    ([ASK, CALL, RESULT, ACK, NUDGE], False),
    ([ASK, CALL, RESULT, NUDGE], False),
    ([ASK, ACK, NUDGE, CALL, RESULT], False),
    ([NUDGE], False),
    ([], False),
])
def test_only_a_nudge_after_a_tool_free_reply_is_a_stall_retry(messages, expected):
    assert is_action_stall_retry(messages) is expected


def _tool_choices(agent, monkeypatch):
    responses = [
        _codex_message_response("I'll inspect the files in this repo now."),
        _codex_tool_call_response(),
        _codex_message_response("The repo holds one Python package."),
    ]
    sent = []

    def _fake_api_call(api_kwargs):
        sent.append(api_kwargs.get("tool_choice"))
        return responses.pop(0)

    monkeypatch.setattr(agent, "_interruptible_api_call", _fake_api_call)
    monkeypatch.setattr("tools.calls.handle_function_call", lambda *a, **k: "ok")
    result = agent.run_conversation("Look through this repo and tell me what is in it.")
    assert result["final_response"] == "The repo holds one Python package."
    return sent


def test_xai_forces_a_tool_only_for_the_immediate_retry(monkeypatch):
    assert _tool_choices(_build_xai_oauth_agent(monkeypatch), monkeypatch) == ["auto", "required", "auto"]


def test_codex_backend_retry_stays_auto(monkeypatch):
    assert _tool_choices(_build_agent(monkeypatch), monkeypatch) == ["auto", "auto", "auto"]
