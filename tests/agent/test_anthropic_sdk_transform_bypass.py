"""Anthropic Messages request-transform bypass: every Hermes entrypoint must send the bytes the typed
SDK path sends, without the SDK re-walking the conversation (#93650 extended to ``messages.*``)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from agent.anthropic_adapter import build_anthropic_client, create_anthropic_message
from agent.sdk_transform_bypass import ESCAPE_HATCH_ENV

_MESSAGE = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}
_FRAMES = [
    {"type": "message_start", "message": _MESSAGE},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "OK"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
    {"type": "message_stop"},
]


def _body() -> dict:
    cache = {"type": "ephemeral"}
    return {
        "model": "claude-test",
        "max_tokens": 64,
        "system": [{"type": "text", "text": "You are Hermes. \u2713", "cache_control": cache}],
        "messages": [
            {"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
                {"type": "text", "text": "read it"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "t", "signature": "sig"},
                {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a", "n": 1.5, "z": None}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "row", "cache_control": cache}]},
        ],
        "tools": [{"name": "read_file", "description": "d", "input_schema": {
            "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}],
        "extra_body": {"session_id": "s1"},
    }


@pytest.fixture
def endpoint():
    """Loopback Messages endpoint: ``(base_url, request bodies as received)``."""
    bodies: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["content-length"]))
            if self.path == "/v1/messages":  # agent construction also POSTs a model-metadata probe
                bodies.append(raw)
            streamed = json.loads(raw).get("stream")
            reply = "".join(f"event: {f['type']}\ndata: {json.dumps(f)}\n\n" for f in _FRAMES) if streamed else json.dumps(
                {**_MESSAGE, "content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn"})
            self.send_response(200)
            self.send_header("content-type", "text/event-stream" if streamed else "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply.encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", bodies
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _main_turn(url):
    from run_agent import AIAgent

    agent = AIAgent(api_key="test-key", base_url=url, provider="custom", api_mode="anthropic_messages",
                    model="claude-test", quiet_mode=True, skip_context_files=True, skip_memory=True)
    return agent._interruptible_streaming_api_call(_body())


@pytest.mark.parametrize("send", [
    _main_turn,
    lambda url: create_anthropic_message(build_anthropic_client("test-key", url), _body()),
    lambda url: create_anthropic_message(build_anthropic_client("test-key", url), _body(), prefer_stream=False),
], ids=["main-turn", "helper-stream", "helper-create"])
def test_same_bytes_without_the_sdk_walking_the_conversation(endpoint, monkeypatch, send):
    from anthropic.resources.messages import messages as sdk_messages

    url, bodies = endpoint
    walked: list[dict] = []
    transform = sdk_messages.maybe_transform
    monkeypatch.setattr(sdk_messages, "maybe_transform", lambda data, kind: walked.append(data) or transform(data, kind))

    assert send(url).content[0].text == "OK"
    monkeypatch.setenv(ESCAPE_HATCH_ENV, "1")
    assert send(url).content[0].text == "OK"

    assert bodies[0] == bodies[1]
    sent = json.loads(bodies[0])
    for field in ("system", "messages", "tools"):
        assert sent[field] == _body()[field]
        assert walked[0][field] == [], f"the SDK walked {field}"
        assert walked[1][field] == _body()[field]


def test_a_client_that_is_not_the_sdk_gets_the_real_conversation():
    """A Messages-shaped stand-in never merges ``extra_body``: placeholders would send an empty chat."""
    seen: list[dict] = []
    reply = SimpleNamespace(content=[], stop_reason="end_turn")
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: seen.append(kw) or reply))

    create_anthropic_message(client, _body())

    assert seen == [_body()]


def test_opaque_family_sends_correct_thinking_to_messages_endpoint(endpoint, monkeypatch):
    """Exercise real config-shaped routes, agent request builder and SDK over loopback."""
    from run_agent import AIAgent

    url, bodies = endpoint
    config = {
        "providers": {
            "loopback": {
                "api": url, "transport": "anthropic_messages",
                "models": {
                    "ep-12345": {"anthropic_model_family": "claude-haiku-4-5"},
                    "ep-67890": {"anthropic_model_family": "claude-haiku-5-5"},
                },
            }
        }
    }
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: config)
    agent = AIAgent(
        api_key="test-key", base_url=url, provider="custom", api_mode="anthropic_messages",
        model="ep-12345", quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    agent.max_tokens = 4096
    agent.reasoning_config = {"enabled": True, "effort": "high"}
    messages = [{"role": "user", "content": "think"}]

    assert agent._interruptible_streaming_api_call(agent._build_api_kwargs(messages)).content[0].text == "OK"
    old = json.loads(bodies[-1])
    assert old["model"] == "ep-12345"
    assert "thinking" not in old

    agent.switch_model("ep-67890", "custom", api_key="test-key", base_url=url, api_mode="anthropic_messages")
    agent.reasoning_config = {"enabled": True, "effort": "high"}
    assert agent._interruptible_streaming_api_call(agent._build_api_kwargs(messages)).content[0].text == "OK"
    new = json.loads(bodies[-1])
    assert new["model"] == "ep-67890"
    assert new["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert new["output_config"] == {"effort": "high"}
    assert all("anthropic_model_family" not in payload for payload in (old, new))
