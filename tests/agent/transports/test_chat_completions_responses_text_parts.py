"""Responses-style text parts must not reach a chat-completions request body.

The Responses adapter writes ``content`` parts typed ``input_text`` / ``output_text``. When a
message in that shape (typically the system prompt, kept as a list of parts) is sent through
the chat-completions transport, strict OpenAI-compatible validators answer with a bare
``HTTP 400 invalid_request_error``. The error is classified as a format error, so the turn
silently falls back to the next model. The transport retypes those parts to ``text``.
"""

import copy

import pytest

from agent.transports import get_transport

_RESPONSES_TYPES = {"input_text", "output_text"}


@pytest.fixture
def transport():
    import agent.transports.chat_completions  # registers the transport

    return get_transport("chat_completions")


def _part_types(messages):
    return {
        part.get("type")
        for msg in messages
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if isinstance(part, dict)
    }


class TestResponsesTextParts:
    def test_system_input_text_parts_are_retyped(self, transport):
        msgs = [
            {"role": "system", "content": [{"type": "input_text", "text": "You are a helpful assistant."}]},
            {"role": "user", "content": "Say OK"},
        ]
        out = transport.convert_messages(msgs)
        assert out[0]["content"] == [{"type": "text", "text": "You are a helpful assistant."}]
        assert out[1] == msgs[1]

    def test_assistant_output_text_parts_are_retyped(self, transport):
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "output_text", "text": "hello"}]},
        ]
        out = transport.convert_messages(msgs)
        assert out[1]["content"] == [{"type": "text", "text": "hello"}]

    def test_other_part_fields_and_types_are_kept(self, transport):
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        msgs = [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "what is this?", "cache_control": {"type": "ephemeral"}},
                image,
            ],
        }]
        out = transport.convert_messages(msgs)
        assert out[0]["content"] == [
            {"type": "text", "text": "what is this?", "cache_control": {"type": "ephemeral"}},
            image,
        ]

    def test_no_responses_parts_leave_the_list_untouched(self, transport):
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": "sys"}]},
            {"role": "user", "content": "plain string"},
        ]
        assert transport.convert_messages(msgs) is msgs

    def test_input_messages_are_not_mutated(self, transport):
        msgs = [
            {"role": "system", "content": [{"type": "input_text", "text": "sys"}]},
            {"role": "user", "content": "hi"},
        ]
        before = copy.deepcopy(msgs)
        transport.convert_messages(msgs)
        assert msgs == before

    def test_request_body_has_no_responses_part_types(self, transport):
        msgs = [
            {"role": "system", "content": [{"type": "input_text", "text": "sys"}]},
            {"role": "user", "content": "hi"},
        ]
        kwargs = transport.build_kwargs(model="some-model", messages=msgs, tools=None)
        assert not (_part_types(kwargs["messages"]) & _RESPONSES_TYPES)
