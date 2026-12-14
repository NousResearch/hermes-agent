"""A call that middleware ends locally (``hermes_cli.middleware.LocalReply``) must read as a
finished reply on every api_mode: valid for the transport, normalized to the text with
``finish_reason="stop"`` and no tool calls, so no transport retries it or falls back."""

import pytest

from agent.turn_recovery import validate_response_shape


@pytest.mark.parametrize("api_mode", ["chat_completions", "anthropic_messages", "codex_responses", "bedrock_converse"])
def test_a_local_reply_is_a_finished_reply_on_every_transport(api_mode):
    from types import SimpleNamespace

    from agent.transports import get_transport
    from agent.turn_truncation import normalize_response_for_agent

    transport = get_transport(api_mode)
    agent = SimpleNamespace(api_mode=api_mode, _get_transport=lambda: transport, _is_anthropic_oauth=False,
                            valid_tool_names=set())
    response = transport.local_reply("Held by spend-reserve: allowance used up.", "some-model")
    assert validate_response_shape(agent, response) == (False, [])
    message = normalize_response_for_agent(agent, response)
    assert (message.content, message.finish_reason, message.tool_calls) == (
        "Held by spend-reserve: allowance used up.", "stop", None)
