"""Regression tests for shutting down abandoned Relay provider stream sockets (#174256)."""

from __future__ import annotations

import socket
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

pytest.importorskip("nemo_relay")

from agent import relay_llm, relay_runtime


@pytest.fixture()
def relay_turn(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile"))
    relay_runtime._reset_for_tests()
    lease = relay_runtime.SESSION_COORDINATOR.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(),
        session_id="session-socket-shutdown",
        platform="cli",
    )
    turn = relay_runtime.SESSION_COORDINATOR.begin_turn(
        lease,
        turn_id="turn-1",
        task_id="task-1",
    )
    lease.host.retain_managed_execution("test.relay_llm_socket_shutdown")
    try:
        yield lease.host.relay, turn
    finally:
        lease.host.release_managed_execution("test.relay_llm_socket_shutdown")
        relay_runtime.SESSION_COORDINATOR.end_turn(turn, outcome="success")
        relay_runtime.SESSION_COORDINATOR.release_conversation(lease)
        relay_runtime._reset_for_tests()


class _SseStream:
    """An SDK-shaped stream over a real httpx response that records who is still reading at close()."""

    def __init__(self, cm):
        self._cm, self.response = cm, cm.__enter__()
        self.second_read, self.reader_exited = threading.Event(), threading.Event()
        self.reader_exited_at_close: list[bool] = []

    def __iter__(self):
        try:
            for line in self.response.iter_lines():
                if line:
                    yield {"line": line}
                    self.second_read.set()
        finally:
            self.reader_exited.set()

    def close(self) -> None:
        self.reader_exited_at_close.append(self.reader_exited.is_set())
        self._cm.__exit__(None, None, None)


def _open(raw: _SseStream):
    return relay_llm.stream(
        {"model": "test-model", "messages": []}, lambda _request: raw,
        session_id="session-socket-shutdown", name="custom", model_name="test-model", finalizer=dict,
        metadata={"api_mode": "bedrock_converse", "api_request_id": "req-1"},
    )


@pytest.mark.parametrize("abandoned_by", ["caller", "relay_failure"])
def test_abandoned_stream_stops_its_reader_before_the_socket_is_closed(relay_turn, abandoned_by):
    """Closing the socket under a blocked read frees an FD number that read still polls, and the
    thread then spins on whatever reuses it (#174256)."""
    relay, _turn = relay_turn
    server = socket.create_server(("127.0.0.1", 0))
    release_server = threading.Event()

    def serve_one_line_then_stall():
        conn, _ = server.accept()
        with conn:
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n6\r\nfirst\n\r\n")
            release_server.wait(60)

    def fail_after_first_chunk(_name, request, _context, next_call):
        async def generate():
            upstream = await next_call(request)
            yield await anext(upstream)
            raise RuntimeError("relay failed mid-stream")

        return generate()

    threading.Thread(target=serve_one_line_then_stall, daemon=True).start()
    if abandoned_by == "relay_failure":
        relay.intercepts.register_llm_stream_execution("test-fail-mid-stream", 1, fail_after_first_chunk)
    client = httpx.Client(timeout=60, trust_env=False)
    raw = _SseStream(client.stream("GET", f"http://127.0.0.1:{server.getsockname()[1]}/"))
    try:
        stream = _open(raw)
        assert next(stream) == {"line": "first"}
        assert raw.second_read.wait(10), "the read-ahead never started"

        if abandoned_by == "caller":
            stream.close()
        else:
            with pytest.raises(RuntimeError, match="relay failed mid-stream"):
                next(stream)

        assert raw.reader_exited.wait(10), "the reader thread outlived its stream"
        assert raw.reader_exited_at_close == [True], "closed once, and never under its reader"
    finally:
        if abandoned_by == "relay_failure":
            relay.intercepts.deregister_llm_stream_execution("test-fail-mid-stream")
        release_server.set()
        client.close()
        server.close()


def test_abandoning_a_reply_that_just_ended_spares_the_request_that_reused_its_connection(relay_turn, monkeypatch):
    """The body's last read hands the connection back to the pool before the reader is done with it."""
    monkeypatch.setattr(relay_llm, "_READER_UNWIND_TIMEOUT", 0)  # the reader is held below: do not wait for it
    server = socket.create_server(("127.0.0.1", 0))
    connection_returned, reader_may_finish = threading.Event(), threading.Event()
    second_request_sent, abandoned = threading.Event(), threading.Event()

    class HeldAfterLastRead(_SseStream):
        def __iter__(self):
            yield from super().__iter__()
            connection_returned.set()
            reader_may_finish.wait(60)

    def serve_two_requests_on_one_connection():
        conn, _ = server.accept()
        with conn:
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n6\r\nfirst\n\r\n0\r\n\r\n")
            conn.recv(65536)
            second_request_sent.set()
            abandoned.wait(60)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nsecond")

    threading.Thread(target=serve_two_requests_on_one_connection, daemon=True).start()
    client = httpx.Client(timeout=60, trust_env=False)
    url = f"http://127.0.0.1:{server.getsockname()[1]}/"
    try:
        stream = _open(HeldAfterLastRead(client.stream("GET", url)))
        assert next(stream) == {"line": "first"}
        assert connection_returned.wait(10), "the first reply never ended"
        with ThreadPoolExecutor(1) as other_request:
            second = other_request.submit(lambda: client.get(url).text)
            assert second_request_sent.wait(10), "the second request did not reuse the connection"
            stream.close()
            abandoned.set()
            assert second.result(10) == "second"
    finally:
        reader_may_finish.set()
        abandoned.set()
        client.close()
        server.close()
