"""DeepSeek's Responses API needs a ``reasoning_text`` on every replayed reasoning item (#133792)."""

import pytest

from agent.codex_responses_adapter import _preflight_codex_input_items
from agent.transports.codex import ResponsesApiTransport


@pytest.mark.parametrize("base_url, content", [
    ("https://api.deepseek.com", [{"type": "reasoning_text", "text": " "}]),
    ("https://api.openai.com/v1", None),
    ("https://tenant.openai.azure.us/openai/v1", None),
    ("https://my-proxy.example.com/deepseek/v1", None),
])
def test_only_deepseeks_own_api_gets_the_placeholder(base_url, content):
    history = [{
        "role": "assistant", "content": "", "codex_reasoning_items": [
            {"type": "reasoning", "encrypted_content": "opaque", "summary": []},
        ],
    }]
    wire = _preflight_codex_input_items(ResponsesApiTransport().convert_messages(history, base_url=base_url))
    item = next(item for item in wire if item["type"] == "reasoning")
    assert item["encrypted_content"] == "opaque" and item.get("content") == content
