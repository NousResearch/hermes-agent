"""A shell hook that answers Claude Code's ``{"continue": false}`` stops the call or the turn."""

from types import SimpleNamespace

import pytest

from agent import shell_hooks
from agent.turn_context import _collect_pre_llm_call_context


@pytest.mark.parametrize("event, stdout, expected", [
    ("pre_tool_call", '{"continue": false, "stopReason": "no writes"}', {"action": "block", "message": "no writes"}),
    ("pre_tool_call", '{"continue": false, "decision": "approve"}',
     {"action": "block", "message": shell_hooks.wire._DEFAULT_BLOCK_MESSAGE}),
    ("pre_llm_call", '{"continue": false, "stopReason": "no"}', {"action": "block", "message": "no"}),
    ("pre_verify", '{"continue": false, "decision": "block", "reason": "keep going"}', None),
    ("pre_tool_call", '{"continue": true}', None),
])
def test_continue_false_wins_over_decision(event, stdout, expected):
    assert shell_hooks.wire._parse_response(event, stdout) == expected


@pytest.mark.parametrize("stdout", [
    '{"continue": false, "stopReason": "   "}',
    '{"decision": "block", "reason": "   "}',
])
def test_blank_reason_still_vetoes_the_turn(monkeypatch, stdout):
    """The turn consumer drops a block without text, so a blank reason used to let the turn run."""
    directive = shell_hooks.wire._parse_response("pre_llm_call", stdout)
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda *_a, **_kw: [directive])
    blocks: list[str] = []
    agent = SimpleNamespace(session_id="s", model="m", platform="cli")
    _collect_pre_llm_call_context(
        agent, effective_task_id="t", turn_id="u", original_user_message="hi", messages=[],
        conversation_history=None, blocks=blocks)
    assert blocks == [shell_hooks.wire._DEFAULT_BLOCK_MESSAGE]
