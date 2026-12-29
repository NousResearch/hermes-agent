"""Regression for mid-stream SSE keepalive frames killing OpenAI-compatible streams.

Gateways send comment keepalives (``:\\n\\n``) or meta-only frames (``event: ping``)
during long reasoning pauses. After any event carrying ``id:``, the stock OpenAI SDK
decoder turned the following blank line into an empty-data event and ``json.loads("")``
raised ``JSONDecodeError: Expecting value: line 1 column 1 (char 0)``, aborting the
turn on both the chat-completions and Responses (``codex_responses``) paths.
"""

import json

import httpx
from openai import OpenAI

from agent.sse_keepalive import install_keepalive_safe_sse_decoder


def test_keepalive_and_meta_only_frames_after_id_event_are_ignored():
    install_keepalive_safe_sse_decoder()
    client = OpenAI(api_key="test-key", max_retries=0)
    decoder = client._make_sse_decoder()
    raw = (
        b"id:1\n"
        b"event:response.reasoning_text.delta\n"
        b":HTTP_STATUS/200\n"
        b'data:{"type":"response.reasoning_text.delta","delta":"thinking"}\n'
        b"\n"
        b":\n"
        b"\n"
        b"event: ping\n"
        b"\n"
        b"retry: 3000\n"
        b"\n"
        b"id:2\n"
        b'data:{"type":"done"}\n'
        b"\n"
    )
    events = list(decoder.iter_bytes(iter([raw])))
    assert [event.json() for event in events] == [
        {"type": "response.reasoning_text.delta", "delta": "thinking"},
        {"type": "done"},
    ]
    assert [event.id for event in events] == ["1", "2"]


def test_chat_completion_stream_survives_mid_stream_keepalive_frames():
    install_keepalive_safe_sse_decoder()

    def chunk(content):
        return {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [
                {"index": 0, "delta": {"content": content}, "finish_reason": None}
            ],
        }

    body = (
        b"id:1\n"
        b"event: message\n"
        b"data: " + json.dumps(chunk("hello")).encode() + b"\n"
        b"\n"
        b":\n"
        b"\n"
        b"event: ping\n"
        b"\n"
        b"id:2\n"
        b"event: message\n"
        b"data: " + json.dumps(chunk(" world")).encode() + b"\n"
        b"\n"
        b"data: [DONE]\n"
        b"\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )

    client = OpenAI(
        api_key="test-key",
        base_url="https://gw.example/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    stream = client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    texts = [
        choice.delta.content
        for event in stream
        for choice in event.choices
        if choice.delta.content
    ]
    assert texts == ["hello", " world"]


def test_responses_stream_survives_mid_stream_keepalive_frames():
    install_keepalive_safe_sse_decoder()

    def delta_frame(delta, sequence_number):
        payload = {
            "type": "response.output_text.delta",
            "content_index": 0,
            "delta": delta,
            "item_id": "msg_1",
            "logprobs": [],
            "output_index": 0,
            "sequence_number": sequence_number,
        }
        return (
            f"id:{sequence_number}\n"
            "event:response.output_text.delta\n"
            ":HTTP_STATUS/200\n"
            f"data:{json.dumps(payload)}\n"
            "\n"
        ).encode()

    body = (
        delta_frame("hello", 1)
        + b":\n\n"
        + b"event: ping\n\n"
        + delta_frame(" world", 2)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )

    client = OpenAI(
        api_key="test-key",
        base_url="https://gw.example",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    stream = client.responses.create(model="m", input="hi", stream=True)
    assert [event.delta for event in stream] == ["hello", " world"]


def test_shared_openai_loader_installs_decoder_compat():
    from agent import process_bootstrap

    openai_cls = process_bootstrap._load_openai_cls()
    assert getattr(
        openai_cls._make_sse_decoder, "_hermes_keepalive_safe_sse_decoder", False
    )
