"""Browser navigation details survive the deterministic compression handoff."""

import json

from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor
from tests.fakes.fake_llm_provider import Error


def test_static_handoff_keeps_browser_navigation_target(fake_llm):
    compressor = ContextCompressor(model="test", quiet_mode=True, protect_first_n=1,
                                   protect_last_n=1, config_context_length=100_000)
    compressor.tail_token_budget = 10
    destination = "https://example.invalid/documentation/version-two/browser-navigation"
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Look up the browser documentation"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "nav-1", "type": "function",
            "function": {"name": "browser_navigate",
                         "arguments": json.dumps({"url": destination})},
        }]},
        {"role": "tool", "tool_call_id": "nav-1", "content": '{"success": true}'},
    ]
    for i in range(10):
        messages.extend([
            {"role": "user", "content": f"Question {i}"},
            {"role": "assistant", "content": f"Reply {i}"},
        ])
    fake_llm.set_aux_responder(lambda _request: Error(404, "model not found"))
    compressed = compressor.compress(messages, force=True)
    (handoff,) = [row["content"] for row in compressed if row.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert "Recovered from a deterministic fallback" in handoff
    completed = handoff.split("## Completed Actions", 1)[1].split("## Active State", 1)[0]
    assert any("[browser_navigate]" in line and destination in line for line in completed.splitlines())
