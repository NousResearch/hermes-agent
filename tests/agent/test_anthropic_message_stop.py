"""Regression coverage for incomplete native Anthropic Messages streams (#121320)."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


def _stream_cm(final_message, events):
    stream = MagicMock()
    stream.__iter__ = MagicMock(return_value=iter(events))
    stream.get_final_message = MagicMock(return_value=final_message)
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=stream)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


def _event(event_type, **fields):
    return SimpleNamespace(type=event_type, **fields)


def _text_delta(text):
    return _event(
        "content_block_delta",
        delta=SimpleNamespace(type="text_delta", text=text),
    )


def _thinking_delta(thinking):
    return _event(
        "content_block_delta",
        delta=SimpleNamespace(type="thinking_delta", thinking=thinking),
    )


def _agent():
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key",
        base_url="https://api.anthropic.com",
        model="claude-test",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.api_mode = "anthropic_messages"
    agent._interrupt_requested = False
    agent._anthropic_client = MagicMock()
    agent._anthropic_api_key = "test-key"
    agent._create_request_anthropic_client = lambda *args, **kwargs: agent._anthropic_client
    return agent


@pytest.mark.parametrize(
    ("dropped_event", "expected_callback"),
    [
        (_thinking_delta("PARTIAL-THOUGHT"), "RECOVERED"),
    ],
)
def test_anthropic_eof_before_message_stop_retries_without_delivering_partial_output(
    monkeypatch, dropped_event, expected_callback,
):
    """A final SDK snapshot cannot turn an unterminated SSE response into success."""
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")
    agent = _agent()
    delivered = []
    agent.stream_delta_callback = delivered.append
    dropped = SimpleNamespace(content=[SimpleNamespace(type="text", text="HALF-ANSWER")], stop_reason="end_turn")
    recovered = SimpleNamespace(content=[SimpleNamespace(type="text", text="RECOVERED")], stop_reason="end_turn")
    agent._anthropic_client.messages.stream.side_effect = [
        _stream_cm(dropped, [_event("message_start"), dropped_event]),
        _stream_cm(recovered, [_event("message_start"), _text_delta("RECOVERED"), _event("message_stop")]),
    ]

    response = agent._interruptible_streaming_api_call({"model": "claude-test"})

    assert response is recovered
    assert agent._anthropic_client.messages.stream.call_count == 2
    assert delivered == [expected_callback]


def test_anthropic_message_stop_accepts_completed_stream_without_retry():
    agent = _agent()
    completed = SimpleNamespace(content=[SimpleNamespace(type="text", text="done")], stop_reason="end_turn")
    agent._anthropic_client.messages.stream.return_value = _stream_cm(
        completed,
        [_event("message_start"), _text_delta("done"), _event("message_stop")],
    )

    assert agent._interruptible_streaming_api_call({"model": "claude-test"}) is completed
    assert agent._anthropic_client.messages.stream.call_count == 1


def test_anthropic_message_stop_without_stop_reason_is_a_drop_not_a_finish():
    """message_stop with no message_delta (so no stop_reason) after text is a cut stream: it must
    come back as the clean-EOF continuation stub, not as a finished reply."""
    from hermes_constants import PARTIAL_STREAM_STUB_ID

    agent = _agent()
    cut = SimpleNamespace(content=[SimpleNamespace(type="text", text="HALF")], stop_reason=None)
    agent._anthropic_client.messages.stream.return_value = _stream_cm(
        cut, [_event("message_start"), _text_delta("HALF"), _event("message_stop")],
    )

    response = agent._interruptible_streaming_api_call({"model": "claude-test"})

    assert response.id == PARTIAL_STREAM_STUB_ID and response._clean_eof is True
    assert response.stop_reason == "max_tokens" and response.content[0].text == "HALF"


def test_auxiliary_anthropic_eof_before_message_stop_raises_empty_stream():
    from agent.anthropic_adapter import _stream_final_message
    from agent.errors import EmptyStreamError

    partial = SimpleNamespace(content=[SimpleNamespace(type="text", text="HALF")], stop_reason="end_turn")
    with pytest.raises(EmptyStreamError, match="message_stop"):
        _stream_final_message(
            lambda **kwargs: _stream_cm(partial, [_event("message_start"), _text_delta("HALF")]),
            {"model": "claude-test"}, "", None, None,
        )


def test_reply_completes_at_message_stop_while_server_holds_the_body_open():
    """An endpoint that keeps the HTTP body open after message_stop must not stall a finished reply."""
    import anthropic
    import httpx

    from agent.anthropic_adapter import create_anthropic_message

    release = threading.Event()
    frames = [
        {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "DONE"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for frame in frames:
                self.wfile.write(f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n".encode())
            self.wfile.flush()
            release.wait(30)  # never closes on its own within the test's budget

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        with httpx.Client(trust_env=False, timeout=60) as http_client:
            client = anthropic.Anthropic(
                api_key="dummy-key", base_url=f"http://127.0.0.1:{server.server_port}", max_retries=0,
                http_client=http_client,
            )
            started = time.monotonic()
            message = create_anthropic_message(
                client, {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
            elapsed = time.monotonic() - started
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert [block.text for block in message.content] == ["DONE"]
    assert message.stop_reason == "end_turn"
    assert elapsed < 10, f"finished reply waited {elapsed:.1f}s for the server to close the body"


def test_compliant_server_reuses_pooled_connection_after_message_stop():
    """Ending at message_stop must still drain immediate EOF so compliant servers keep HTTP/1.1 keep-alive."""
    import anthropic
    import httpx

    from agent.anthropic_adapter import create_anthropic_message

    frames = [
        {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "OK"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ]
    payload = "".join(f"event: {f['type']}\ndata: {json.dumps(f)}\n\n" for f in frames).encode()
    peers: set[tuple[str, int]] = set()

    class KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            peers.add(self.client_address)
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        with httpx.Client(trust_env=False, timeout=15) as http_client:
            client = anthropic.Anthropic(
                api_key="dummy-key", base_url=f"http://127.0.0.1:{server.server_port}", max_retries=0,
                http_client=http_client,
            )
            for _ in range(3):
                msg = create_anthropic_message(
                    client, {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
                assert [block.text for block in msg.content] == ["OK"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert len(peers) == 1, f"expected 1 reused TCP connection, opened {len(peers)}"


def test_chunked_server_withholding_zero_chunk_exits_promptly_at_message_stop():
    """A chunked HTTP/1.1 proxy that flushes message_stop + chunk CRLF but withholds 0\\r\\n\\r\\n must not stall."""
    import anthropic
    import httpx

    from agent.anthropic_adapter import create_anthropic_message

    release = threading.Event()
    frames = [
        {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "DONE"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ]
    payload = "".join(f"event: {f['type']}\ndata: {json.dumps(f)}\n\n" for f in frames).encode()

    class ChunkedHoldHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            # Flush the data chunk, then send the chunk footer and periodic keepalive chunks separately
            # beyond the 50 ms drain budget while withholding the terminating 0\r\n\r\n chunk.
            self.wfile.write(f"{len(payload):x}\r\n".encode() + payload)
            self.wfile.flush()
            try:
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                heartbeat = b": keepalive\n\n"
                hb_chunk = f"{len(heartbeat):x}\r\n".encode() + heartbeat + b"\r\n"
                # Keep sending 15 ms heartbeats until the client exits, distinguishing a cumulative
                # 50 ms deadline from a per-read timeout that would reset on every chunk.
                while not release.wait(0.015):
                    self.wfile.write(hb_chunk)
                    self.wfile.flush()
            except OSError:
                return

    server = ThreadingHTTPServer(("127.0.0.1", 0), ChunkedHoldHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        with httpx.Client(trust_env=False, timeout=60) as http_client:
            client = anthropic.Anthropic(
                api_key="dummy-key", base_url=f"http://127.0.0.1:{server.server_port}", max_retries=0,
                http_client=http_client,
            )
            started = time.monotonic()
            msg = create_anthropic_message(
                client, {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
            elapsed = time.monotonic() - started
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert [block.text for block in msg.content] == ["DONE"]
    assert elapsed < 5, f"chunked held-open reply waited {elapsed:.1f}s"


@pytest.mark.parametrize("stream", [True, False])
def test_capitalised_stop_reason_reads_like_the_anthropic_one(stream):
    """A gateway that answers MAX_TOKENS still reports a cut reply, on the streamed and the plain wire."""
    import anthropic
    import httpx

    from agent.anthropic_adapter import create_anthropic_message
    from agent.transports import get_transport

    message = {"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
               "content": [{"type": "text", "text": "CUT"}], "stop_reason": "MAX_TOKENS", "stop_sequence": None,
               "usage": {"input_tokens": 1, "output_tokens": 1}}
    frames = [
        {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "CUT"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "MAX_TOKENS", "stop_sequence": None}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ]

    def reply(request):
        if json.loads(request.content).get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text="".join(
                f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n" for frame in frames))
        return httpx.Response(200, json=message)

    with httpx.Client(transport=httpx.MockTransport(reply)) as http_client:
        client = anthropic.Anthropic(api_key="dummy-key", base_url="http://gateway.test", max_retries=0, http_client=http_client)
        response = create_anthropic_message(
            client, {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}, prefer_stream=stream)
    assert get_transport("anthropic_messages").normalize_response(response).finish_reason == "length"
