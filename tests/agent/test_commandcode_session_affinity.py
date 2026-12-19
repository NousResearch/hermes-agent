"""CommandCode-Session-Id rides on every CommandCode request, on every transport (#172231)."""

from __future__ import annotations

import pytest

from agent import auxiliary_client as aux
from agent.chat_completion_helpers import build_api_kwargs
from run_agent import AIAgent

_MSGS = [{"role": "user", "content": "hi"}]
_CC = "https://api.commandcode.ai/provider/v1"
_HDR = "CommandCode-Session-Id"


def _agent(provider, model, base_url, api_mode=None, session_id="sess-cc-1"):
    agent = AIAgent(api_key="test-key", base_url=base_url, model=model, provider=provider,
                    quiet_mode=True, skip_context_files=True, skip_memory=True, session_id=session_id)
    if api_mode:
        agent.api_mode = api_mode
        agent._transport = None
        agent._anthropic_base_url = base_url
    return agent


@pytest.mark.parametrize("provider, model, api_mode", [
    ("commandcode", "deepseek/deepseek-v4-flash", None),  # chat_completions
    ("commandcode-anthropic", "claude-sonnet-4-6", "anthropic_messages"),
    ("custom", "deepseek/deepseek-v4-flash", None),  # URL-only detection
])
def test_main_turn_sends_a_stable_session_id_on_every_commandcode_transport(provider, model, api_mode):
    agent = _agent(provider, model, _CC, api_mode)
    first = build_api_kwargs(agent, _MSGS)["extra_headers"][_HDR]
    second = build_api_kwargs(agent, _MSGS)["extra_headers"][_HDR]
    assert first == second == "sess-cc-1"
    if api_mode is None:
        # A caller-pinned header (request_overrides) wins whatever its casing, and is not duplicated.
        agent.request_overrides = {"extra_headers": {"commandcode-session-id": "pinned"}}
        headers = build_api_kwargs(agent, _MSGS)["extra_headers"]
        assert [k for k in headers if k.lower() == _HDR.lower()] == ["commandcode-session-id"]
    for other in (_agent("openrouter", "x/y", "https://openrouter.ai/api/v1"),
                  _agent("custom", "x", "https://evil.example.com/api.commandcode.ai/provider/v1")):
        assert _HDR not in (build_api_kwargs(other, _MSGS).get("extra_headers") or {})


def test_auxiliary_and_stateless_calls_carry_a_valid_session_id():
    token = aux.set_runtime_main("commandcode", "deepseek/deepseek-v4-flash", base_url=_CC, session_id="sess-cc-1")
    try:
        kwargs = aux._build_call_kwargs("commandcode", "deepseek/deepseek-v4-flash", _MSGS, base_url=_CC)
        assert kwargs["extra_headers"][_HDR] == "sess-cc-1"
    finally:
        aux.reset_runtime_main(token)
    # No conversation (commit message, one-shot summary): an ephemeral id, never a missing header.
    from agent import portal_tags
    tokens = (aux._RUNTIME_MAIN_CONTEXT.set(None), portal_tags.set_conversation_context(None),
              portal_tags.set_affinity_scope(None))
    try:
        oneshot = aux._build_call_kwargs("commandcode", "deepseek/deepseek-v4-flash", _MSGS, base_url=_CC)
    finally:
        aux._RUNTIME_MAIN_CONTEXT.reset(tokens[0])
        portal_tags.reset_conversation_context(tokens[1])
        portal_tags.reset_affinity_scope(tokens[2])
    value = oneshot["extra_headers"][_HDR]
    assert value.startswith("oneshot-")
    # The vendor accepts printable ASCII up to 256 characters.
    long_id = "sess-\n\t-αβγ-" + "a" * 300
    value = build_api_kwargs(_agent("commandcode", "deepseek/deepseek-v4-flash", _CC, session_id=long_id),
                             _MSGS)["extra_headers"][_HDR]
    assert len(value) <= 256 and all(0x20 <= ord(ch) <= 0x7E for ch in value)
