"""Regression for #170593: completed Anthropic tool_use JSON must parse strictly.

The SDK streams tool arguments through a partial-mode parser, so a completed
block with truncated JSON can survive as a valid-looking assistant response.
Parallel sibling calls must not execute before the malformed block is rejected.
"""

from types import SimpleNamespace

import pytest


class _StreamContext:
    def __init__(self, stream):
        self._stream = stream

    def __enter__(self):
        return self._stream

    def __exit__(self, *args):
        return False


def _sdk_stream(events):
    from anthropic import NOT_GIVEN
    from anthropic._models import construct_type_unchecked
    from anthropic.lib.streaming import MessageStream
    from anthropic.types import RawMessageStreamEvent

    raw = [
        construct_type_unchecked(type_=RawMessageStreamEvent, value=event)
        for event in events
    ]
    return MessageStream(iter(raw), output_format=NOT_GIVEN)


def _anthropic_agent(events):
    from run_agent import AIAgent

    stream_context = _StreamContext(_sdk_stream(events))
    client = SimpleNamespace(
        messages=SimpleNamespace(stream=lambda **kwargs: stream_context)
    )
    agent = AIAgent(
        api_key="test-key",
        base_url="https://example.com/v1",
        model="claude-opus-4-7",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.api_mode = "anthropic_messages"
    agent._create_request_anthropic_client = lambda *args, **kwargs: client
    return agent


def _message_start():
    return {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-4-7",
            "content": [],
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    }


def _tool_block(index, block_id, name, deltas):
    events = [
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {
                "type": "tool_use",
                "id": block_id,
                "name": name,
                "input": {},
            },
        }
    ]
    events.extend(
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": delta},
        }
        for delta in deltas
    )
    events.append({"type": "content_block_stop", "index": index})
    return events


def _message_end(stop_reason="tool_use"):
    return [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 20},
        },
        {"type": "message_stop"},
    ]


def test_truncated_completed_tool_block_rejects_parallel_batch(monkeypatch):
    from agent.errors import EmptyStreamError

    monkeypatch.setenv("HERMES_STREAM_RETRIES", "0")
    events = [
        _message_start(),
        *_tool_block(
            0,
            "call_1",
            "read_file",
            ['{"path":"notes.md","offset":1,"limit":3}'],
        ),
        *_tool_block(
            1,
            "call_2",
            "todo_list",
            ['{"todos":[{"content":"pro'],
        ),
        *_message_end(),
    ]
    agent = _anthropic_agent(events)

    with pytest.raises(EmptyStreamError, match="tool_use block 1"):
        agent._interruptible_streaming_api_call(
            {"model": "claude-opus-4-7", "messages": [], "max_tokens": 32}
        )


def test_valid_parallel_tool_blocks_still_complete():
    events = [
        _message_start(),
        *_tool_block(
            0,
            "call_1",
            "read_file",
            ['{"path":"notes.md",', '"offset":1,"limit":3}'],
        ),
        *_tool_block(
            1,
            "call_2",
            "todo_list",
            ['{"todos":[{"id":"1",', '"content":"project notes"}]}'],
        ),
        *_message_end(),
    ]
    agent = _anthropic_agent(events)

    response = agent._interruptible_streaming_api_call(
        {"model": "claude-opus-4-7", "messages": [], "max_tokens": 32}
    )

    tool_blocks = [block for block in response.content if block.type == "tool_use"]
    assert [(block.id, block.input) for block in tool_blocks] == [
        ("call_1", {"path": "notes.md", "offset": 1, "limit": 3}),
        ("call_2", {"todos": [{"id": "1", "content": "project notes"}]}),
    ]


def test_relay_accumulator_rejects_truncated_tool_json():
    from agent import relay_llm
    from agent.errors import EmptyStreamError

    accumulator = relay_llm.AnthropicStreamAccumulator()
    accumulator.observe(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "call_1",
                "name": "read_file",
                "input": {},
            },
        }
    )
    accumulator.observe(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"path":'},
        }
    )

    with pytest.raises(EmptyStreamError, match="tool_use block 0"):
        accumulator.finalize()
