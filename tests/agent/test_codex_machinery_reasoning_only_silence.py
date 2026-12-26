"""A reasoning-only Codex reply to a machinery turn is "nothing to add" (extends #139767).

On ``codex_responses`` a reply with encrypted reasoning and no visible text or tool call is
what an EMPTY answer looks like, but the adapter marks it ``finish_reason="incomplete"`` for
untrusted-completed issuers, which routed it into the Codex continuation (a bare replay or the
"only internal reasoning" nudge) before ``recover_empty_response``'s machinery quiet exit could
run. The model's second attempt then spoke to the user unprompted. Human turns, output-budget
truncation and mid-task machinery turns (a tool already ran) keep the continuation.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from gateway.response_filters import is_intentional_silence_agent_result
from tests.agent.test_run_agent_codex_responses import (
    _build_agent,
    _codex_message_response,
    _codex_reasoning_only_response,
    _codex_tool_call_response,
)

NOTICE = "[ASYNC DELEGATION BATCH COMPLETE - deleg_1] status=interrupted"


def _drive(agent, monkeypatch, responses):
    calls = {"n": 0}

    def _fake_api_call(api_kwargs):
        calls["n"] += 1
        return responses.pop(0)

    monkeypatch.setattr(agent, "_interruptible_api_call", _fake_api_call)
    return calls


def _max_output_reasoning_only():
    resp = _codex_reasoning_only_response(encrypted_content="enc_cut")
    resp.status = "incomplete"
    resp.incomplete_details = SimpleNamespace(reason="max_output_tokens")
    return resp


@pytest.mark.parametrize("display_kind", ["internal_notification", "async_delegation_complete", "process_complete"])
def test_reasoning_only_reply_to_machinery_turn_ends_quietly(monkeypatch, display_kind):
    agent = _build_agent(monkeypatch)
    calls = _drive(agent, monkeypatch, [
        _codex_reasoning_only_response(),
        _codex_message_response("Hi! How can I help you today?"),  # must never be asked for
    ])

    result = agent.run_conversation(NOTICE, persist_user_display_kind=display_kind)

    assert calls["n"] == 1
    assert result["turn_exit_reason"] == "notification_no_reply"
    assert result["final_response"] == ""
    last = result["messages"][-1]
    assert last["role"] == "assistant" and last["content"] == "[SILENT]"
    assert is_intentional_silence_agent_result(result, result["final_response"])


def test_reasoning_only_reply_on_human_turn_still_continues(monkeypatch):
    agent = _build_agent(monkeypatch)
    calls = _drive(agent, monkeypatch, [
        _codex_reasoning_only_response(),
        _codex_message_response("Here is the answer."),
    ])

    result = agent.run_conversation("What is two plus two?")

    assert calls["n"] == 2
    assert result["final_response"] == "Here is the answer."
    assert result.get("turn_exit_reason") != "notification_no_reply"


def test_output_budget_cutoff_on_machinery_turn_still_continues(monkeypatch):
    agent = _build_agent(monkeypatch)
    calls = _drive(agent, monkeypatch, [
        _max_output_reasoning_only(),
        _codex_message_response("Handled the notice."),
    ])

    result = agent.run_conversation(NOTICE, persist_user_display_kind="internal_notification")

    assert calls["n"] == 2
    assert result["final_response"] == "Handled the notice."
    assert result.get("turn_exit_reason") != "notification_no_reply"


def test_machinery_turn_with_tool_round_this_turn_still_continues(monkeypatch):
    """The model acted on the notice (a tool row follows the machinery user row): it is
    mid-task, so a reasoning-only reply keeps the Codex continuation."""
    agent = _build_agent(monkeypatch)
    calls = _drive(agent, monkeypatch, [
        _codex_tool_call_response(),
        _codex_reasoning_only_response(),
        _codex_message_response("Build is green."),
    ])

    def _fake_execute_tool_calls(assistant_message, messages, effective_task_id, *_args):
        for call in assistant_message.tool_calls:
            messages.append({"role": "tool", "tool_call_id": call.id, "content": "{\"ok\":true}"})

    monkeypatch.setattr(agent, "_execute_tool_calls", _fake_execute_tool_calls)

    result = agent.run_conversation(NOTICE, persist_user_display_kind="internal_notification")

    assert calls["n"] == 3
    assert result["final_response"] == "Build is green."
    assert result.get("turn_exit_reason") != "notification_no_reply"
