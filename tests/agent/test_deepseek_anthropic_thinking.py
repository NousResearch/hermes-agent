"""DeepSeek's Anthropic wire, on its own host or behind a relay, answers 400 "The `content[].thinking` in
the thinking mode must be passed back to the API" when a prior turn's thinking block is missing. It signs
its own blocks (a UUID), so a signature is no reason to strip one; ``redacted_thinking`` is 422 there."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize("url", [None, "https://api.anthropic.com", "https://inference-api.nousresearch.com/anthropic"])
def test_deepseek_model_name_does_not_override_native_signature_contract(url):
    from agent.anthropic_message_convert import _manage_thinking_signatures
    block = {"type": "thinking", "thinking": "signed native reasoning", "signature": "sig"}
    messages = [{"role": "assistant", "content": [dict(block), {"type": "text", "text": "answer"}]}]
    _manage_thinking_signatures(messages, url, "deepseek-v4")
    assert messages[0]["content"][0] == block


@pytest.mark.parametrize("host", ["https://proxy.example/anthropic", "https://api.deepseek.com/anthropic"])
@pytest.mark.parametrize(("model", "kept"), [
    ("vendor/deepseek-v4", [{"type": "thinking", "thinking": "unsigned"}, {"type": "thinking", "thinking": "signed"}]),
    (" DeepSeek-Pro ", [{"type": "thinking", "thinking": "unsigned"}, {"type": "thinking", "thinking": "signed"}]),
    ("deepseek-chat", []),  # non-thinking DeepSeek and unrelated models: generic third-party strip
    ("vendor/other-model", []),
])
def test_deepseek_gets_every_thinking_block_of_older_tool_turns_back(host, model, kept):
    if not kept and "api.deepseek.com" in host:
        pytest.skip("every model on DeepSeek's own host follows its contract")
    import copy
    from agent.anthropic_message_convert import convert_messages_to_anthropic
    history = [
        {"role": "user", "content": "inspect"},
        {"role": "assistant", "content": "checking", "reasoning_details": [
            {"type": "thinking", "thinking": "unsigned", "cache_control": {"type": "ephemeral"}},
            {"type": "thinking", "thinking": "signed", "signature": "76aef10f-3f0b-4e0b-a3ab-9656acd4b622"},
            {"type": "redacted_thinking", "data": "redacted-signature"},
        ], "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "inspect", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        {"role": "assistant", "content": "done"},
    ]
    snapshot = copy.deepcopy(history)
    _, result = convert_messages_to_anthropic(history, base_url=host, model=model)
    assistant = next(m for m in result if m["role"] == "assistant")
    assert [b for b in assistant["content"] if b.get("type") in {"thinking", "redacted_thinking"}] == kept
    assert history == snapshot
