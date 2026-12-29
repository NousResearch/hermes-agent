"""A resumed Anthropic tool turn replays the same text as the live request.

Regression for #179016: AnthropicTransport keeps the raw ordered blocks in
``anthropic_content_blocks`` while ``build_assistant_message`` stores the
assistant text stripped. Replaying the untrimmed live block made the first
request after a session reload differ from the live one, losing prompt-cache
hits from that turn onward.
"""

from types import SimpleNamespace as NS

from agent.chat_completion_helpers import build_assistant_message
from agent.transports.anthropic import AnthropicTransport
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

_TOOLS = [{"type": "function", "function": {"name": "look", "description": "d", "parameters": {"type": "object"}}}]


def _build_kwargs(transport, history):
    return transport.build_kwargs(
        "claude-opus-5-6", history, _TOOLS, max_tokens=1000,
        base_url="https://api.anthropic.com",
        reasoning_config={"enabled": True, "effort": "low"},
    )


def _assistant_text_blocks(request):
    assistant = next(m for m in request["messages"] if m["role"] == "assistant")
    return [b["text"] for b in assistant["content"] if b["type"] == "text"]


def test_resumed_anthropic_tool_turn_replays_the_live_text(tmp_path):
    transport = AnthropicTransport()
    agent = NS(
        verbose_logging=False, reasoning_callback=None, stream_delta_callback=None, _stream_callback=None,
        _extract_reasoning=lambda m: m.reasoning, _strip_think_blocks=lambda text: text,
        _needs_thinking_reasoning_pad=lambda: False, _split_responses_tool_id=lambda value: (value, None),
        _derive_responses_function_call_id=lambda call_id, item_id: item_id,
    )
    reply = transport.normalize_response(NS(stop_reason="tool_use", content=[
        NS(type="thinking", thinking="t", signature="sig"),
        NS(type="text", text="\n\nLet me look at the file."),
        NS(type="tool_use", id="toolu_1", name="look", input={"a": 1}),
    ]))
    live = [
        {"role": "user", "content": "hi"},
        build_assistant_message(agent, reply, "tool_calls"),
        {"role": "tool", "tool_call_id": "toolu_1", "content": "ok"},
        {"role": "user", "content": "next"},
    ]

    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.sessions.create(NewSession(session_id="s", source="cli"))
        for message in live:
            store.messages.append("s", NewMessage.from_live(message))
        resumed = [row.as_openai_message() for row in store.messages.read_conversation("s")]

    live_text = _assistant_text_blocks(_build_kwargs(transport, live))
    resumed_text = _assistant_text_blocks(_build_kwargs(transport, resumed))
    assert live_text == ["Let me look at the file."]
    assert resumed_text == live_text
