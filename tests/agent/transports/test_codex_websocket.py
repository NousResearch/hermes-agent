"""The Codex WebSocket transport against a real local server that speaks both WebSocket and HTTP on one port.

Requests go through the agent's own request path (worker thread, watchdogs, OpenAI SDK client), so every
test also proves which transport carried the request and how often it was sent."""

import json
import socket
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler

import openai
import pytest
from websockets.exceptions import ConnectionClosed
from websockets.server import ServerProtocol
from websockets.sync.server import ServerConnection

from agent.error_classifier import FailoverReason, classify_api_error
from agent.transports import codex_websocket

DROP, HANG = "drop", "hang"
PARTIAL = {"type": "response.output_text.delta", "delta": "half an ans", "item_id": "m", "output_index": 0}
USER = {"type": "message", "role": "user", "content": "read a.txt"}
CALL = {"type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": "{}"}
RESULT = {"type": "function_call_output", "call_id": "call_1", "output": "END"}
REASONING = {"type": "reasoning", "encrypted_content": "sealed", "summary": []}
TRACE_1 = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
TRACE_2 = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b8-01"


def message(text):
    return {"type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
            "content": [{"type": "output_text", "text": text}]}


def answer(response_id, *items):
    """A complete response, with the server-side fields a replayed item no longer has."""
    done = [{"type": "response.output_item.done", "output_index": i, "item": {
        **item, "id": f"item_{i}", "status": "completed",
        **({"content": [{**part, "annotations": [], "logprobs": []} for part in item["content"]]}
           if "content" in item else {})}} for i, item in enumerate(items)]
    return [{"type": "codex.rate_limits", "rate_limits": {}}, {"type": "response.created", "response": {"id": response_id}},
            *done, {"type": "response.completed", "response": {
                "id": response_id, "status": "completed",
                "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}}}]


class CodexServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = daemon_threads = True

    def __init__(self, *replies):
        super().__init__(("127.0.0.1", 0), None)
        self.replies = list(replies)  # one per WebSocket request; DROP / HANG as the last element
        self.connections, self.frames, self.posts = [], [], []  # handshake headers, (connection, frame), bodies
        self.post_headers = []
        self.hung_up = threading.Event()
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def finish_request(self, request, client_address):
        if request.recv(4, socket.MSG_PEEK) == b"POST":
            _Post(request, client_address, self)
        else:
            self._websocket(ServerConnection(request, ServerProtocol()))

    def _websocket(self, conn):
        conn.handshake()
        self.connections.append(conn.request.headers)
        number = len(self.connections)
        try:
            for text in conn:
                self.frames.append((number, json.loads(text)))
                for event in self.replies.pop(0):
                    if event == DROP:
                        return conn.socket.shutdown(socket.SHUT_RDWR)
                    if event == HANG:
                        break  # the socket stays open and silent
                    conn.send(json.dumps(event))
        except ConnectionClosed:
            pass
        finally:
            self.hung_up.set()


class _Post(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.post_headers.append(self.headers)
        self.server.posts.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in answer("resp_http", message("over http"))).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def serve(tmp_path, monkeypatch):
    """``serve(*replies)`` -> (server, agent, ask); ``ask(input, **fields)`` runs one request to its answer."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(codex_websocket, "is_official_codex_base_url", lambda url: True)
    opened = []

    def start(*replies):
        from run_agent import AIAgent
        server = CodexServer(*replies)
        agent = AIAgent(model="gpt-6.3-astra", provider="openai-codex", api_key="key-1", api_mode="codex_responses",
                        base_url=f"http://127.0.0.1:{server.server_address[1]}/codex", quiet_mode=True,
                        skip_context_files=True, skip_memory=True, platform="cli")
        opened.append((server, agent))

        def ask(*items, **fields):
            request = {"model": "gpt-6.3-astra", "instructions": "be brief", "store": False, "input": list(items)}
            return agent._interruptible_api_call({**request, **fields})
        return server, agent, ask

    yield start
    for server, agent in opened:
        agent.close()
        server.shutdown()
        server.server_close()


def test_only_a_provable_extension_is_sent_as_new_items(serve):
    server, _, ask = serve(answer("r1", REASONING, CALL), answer("r2", message("done")), answer("r3", message("again")),
                           answer("r4", message("last")))
    first = ask(USER)
    assert [item.type for item in first.output] == ["reasoning", "function_call"]
    assert first.output[1].call_id == "call_1" and first.usage.input_tokens == 7
    ask(USER, REASONING, CALL, RESULT)
    follow_up = {**USER, "content": "and again"}
    ask(USER, REASONING, CALL, RESULT, {**message("done"), "phase": "commentary"}, follow_up)  # the answer was altered
    ask({**USER, "content": "read b.txt"}, REASONING, CALL, RESULT, {**message("done"), "phase": "commentary"},
        follow_up, message("again"), follow_up)  # an earlier item was rewritten
    sent = [(frame.get("previous_response_id"), len(frame["input"])) for _, frame in server.frames]
    assert sent == [(None, 1), ("r1", 1), (None, 6), (None, 8)]
    assert server.frames[1][1]["input"] == [RESULT]
    assert len(server.connections) == 1 and not server.posts


def test_a_new_traceparent_keeps_the_socket_but_a_new_account_does_not(serve):
    server, _, ask = serve(answer("r1", CALL), answer("r2", CALL), answer("r3", message("done")))
    ask(USER, extra_headers={"traceparent": TRACE_1, "chatgpt-account-id": "a"})
    ask(USER, CALL, RESULT, extra_headers={"Traceparent": TRACE_2, "chatgpt-account-id": "a"})
    ask(USER, CALL, RESULT, CALL, RESULT, extra_headers={"traceparent": TRACE_2, "chatgpt-account-id": "b"})
    assert [number for number, _ in server.frames] == [1, 1, 2]
    assert [headers["traceparent"] for headers in server.connections] == [TRACE_1, TRACE_2]
    assert server.frames[1][1]["previous_response_id"] == "r1" and server.frames[1][1]["input"] == [RESULT]
    assert "previous_response_id" not in server.frames[2][1] and len(server.frames[2][1]["input"]) == 5


def test_a_changed_field_resends_everything_and_a_changed_credential_reconnects(serve):
    server, agent, ask = serve(answer("r1", CALL), answer("r2", CALL), answer("r3", message("ok")))
    ask(USER)
    ask(USER, CALL, RESULT, instructions="be thorough")
    assert "previous_response_id" not in server.frames[1][1] and len(server.frames[1][1]["input"]) == 3
    assert agent._adopt_openai_credentials("key-2", agent.base_url, reason="test")
    ask(USER, CALL, RESULT, CALL, RESULT, instructions="be thorough")  # would extend r2 on the old connection
    assert [number for number, _ in server.frames] == [1, 1, 2]
    assert "previous_response_id" not in server.frames[2][1]
    assert [headers["Authorization"] for headers in server.connections] == ["Bearer key-1", "Bearer key-2"]


def test_a_drop_before_any_output_is_answered_over_http_once_and_the_second_ends_the_socket(serve):
    created = answer("lost")[:2]
    # A refused field comes without ``code``/``param`` on the socket; error recovery needs HTTP's wording.
    vague = {"type": "error", "status": 400, "error": {"type": "invalid_request_error", "code": None, "message": "bad"}}
    server, _, ask = serve(answer("r1", CALL), [*created, DROP], [vague])
    ask(USER, extra_headers={"traceparent": TRACE_1})
    history = (USER, CALL, RESULT)
    assert ask(*history, extra_headers={"traceparent": TRACE_2}).output[0].content[0].text == "over http"
    assert server.post_headers[0]["traceparent"] == TRACE_2
    assert [frame.get("previous_response_id") for _, frame in server.frames] == [None, "r1"]
    assert [post["input"] for post in server.posts] == [list(history)]  # whole request, not the new items
    ask(*history)
    ask(*history)
    assert len(server.frames) == 3 and len(server.posts) == 3


def test_a_drop_after_output_started_is_retried_like_a_dropped_http_stream(serve):
    server, agent, ask = serve([*answer("lost")[:2], PARTIAL, DROP], answer("r2", message("whole answer")))
    shown = []
    agent.stream_delta_callback = shown.append
    assert ask(USER).output[0].content[0].text == "whole answer"
    assert "half an ans" in "".join(filter(None, shown))
    assert [number for number, _ in server.frames] == [1, 2] and not server.posts


def test_an_interrupt_ends_a_blocked_read_and_the_next_request_reconnects(serve):
    server, agent, ask = serve([*answer("slow")[:2], PARTIAL, HANG], answer("r2", message("fresh")))
    shown = threading.Event()  # the read after this text is the one that blocks
    agent.stream_delta_callback = lambda text: shown.set()
    threading.Thread(target=lambda: shown.wait(30) and agent.interrupt("stop"), daemon=True).start()
    started = time.monotonic()
    with pytest.raises(InterruptedError):
        ask(USER)
    assert server.hung_up.wait(5), "the abandoned request still holds its connection"
    assert time.monotonic() - started < 10
    agent.clear_interrupt()
    assert ask(USER).output[0].content[0].text == "fresh"
    assert len(server.connections) == 2 and not server.posts


def test_the_config_switch_keeps_every_request_on_http(serve, tmp_path):
    (tmp_path / "config.yaml").write_text("agent:\n  codex_websocket: false\n", encoding="utf-8")
    server, _, ask = serve()
    assert ask(USER).output[0].content[0].text == "over http"
    ask(USER, CALL, RESULT)
    assert not server.connections and len(server.posts) == 2


@pytest.mark.parametrize("status, code, error_type, reason", [
    (401, "token_expired", openai.AuthenticationError, FailoverReason.auth),
    (429, "usage_limit_reached", openai.RateLimitError, FailoverReason.rate_limit),
    (400, "context_length_exceeded", openai.BadRequestError, FailoverReason.context_overflow),
])
def test_an_error_frame_raises_what_http_raises(serve, status, code, error_type, reason):
    error = {"type": code, "code": code, "message": f"refused: {code}", "resets_in_seconds": 90}
    server, _, ask = serve([{"type": "error", "status": status, "error": error, "headers": {"retry-after": "90"}}])
    with pytest.raises(error_type) as raised:
        ask(USER)
    assert raised.value.status_code == status and raised.value.body == error
    assert raised.value.response.headers["retry-after"] == "90"
    assert classify_api_error(raised.value, provider="openai-codex", model="gpt-6.3-astra").reason is reason
    assert len(server.frames) == 1 and not server.posts
