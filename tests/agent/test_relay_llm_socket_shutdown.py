"""Regression tests for shutting down abandoned Relay provider stream sockets (#174256)."""

from __future__ import annotations

import socket
import threading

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
        stream = relay_llm.stream(
            {"model": "test-model", "messages": []}, lambda _request: raw,
            session_id="session-socket-shutdown", name="custom", model_name="test-model", finalizer=dict,
            metadata={"api_mode": "bedrock_converse", "api_request_id": "req-1"},
        )
        assert next(stream) == {"line": "first"}
        assert raw.second_read.wait(10), "the read-ahead never started"

        if abandoned_by == "caller":
            stream.close()
        else:
            with pytest.raises(RuntimeError, match="relay failed mid-stream"):
                next(stream)

        assert raw.reader_exited.wait(10), "the reader thread outlived its stream"
        assert False not in raw.reader_exited_at_close, "the socket was closed under its reader"
    finally:
        if abandoned_by == "relay_failure":
            relay.intercepts.deregister_llm_stream_execution("test-fail-mid-stream")
        release_server.set()
        client.close()
        server.close()
