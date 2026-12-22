"""Regression tests for shutting down abandoned Relay provider stream sockets (#174256)."""

from __future__ import annotations

import socket
import threading
from types import SimpleNamespace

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


def _start_stalling_sse_server():
    """Start a loopback HTTP/1.1 chunked SSE server that sends one chunk then stalls."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    stop = threading.Event()
    first_chunk_sent = threading.Event()

    def serve() -> None:
        try:
            conn, _ = srv.accept()
        except OSError:
            return
        try:
            conn.recv(4096)
            payload = b'data: {"delta": "first"}\n\n'
            response = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                + f"{len(payload):x}\r\n".encode()
                + payload
                + b"\r\n"
            )
            conn.sendall(response)
            first_chunk_sent.set()
            stop.wait(15.0)
        finally:
            conn.close()
            srv.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return port, stop, first_chunk_sent, thread


class _HttpxStreamWrapper:
    """Minimal openai.Stream-shaped wrapper around a real httpx streaming response."""

    def __init__(self, cm, *, second_read_started: threading.Event, reader_exited: threading.Event):
        self._cm = cm
        self.response = cm.__enter__()
        self._second_read_started = second_read_started
        self._reader_exited = reader_exited
        self.close_calls = 0
        self.close_saw_reader_exited: list[bool] = []

    def __iter__(self):
        yielded = 0
        try:
            for line in self.response.iter_lines():
                if line.startswith("data: "):
                    yielded += 1
                    yield {"delta": line[6:]}
                    if yielded == 1:
                        self._second_read_started.set()
        except BaseException:
            raise
        finally:
            self._reader_exited.set()

    def close(self) -> None:
        self.close_calls += 1
        self.close_saw_reader_exited.append(self._reader_exited.is_set())
        self._cm.__exit__(None, None, None)


def test_close_abandoned_httpx_stream_unblocks_reader_before_raw_close(relay_turn):
    """Closing a managed stream while its worker thread is blocked in httpcore recv
    must shut down the socket so the worker exits before raw_stream.close() runs."""
    del relay_turn
    port, stop_server, _sent, server_thread = _start_stalling_sse_server()
    second_read_started = threading.Event()
    reader_exited = threading.Event()
    wrappers: list[_HttpxStreamWrapper] = []
    client = httpx.Client(timeout=httpx.Timeout(connect=5.0, read=60.0, write=5.0, pool=5.0))

    def open_stream(_request):
        wrapper = _HttpxStreamWrapper(
            client.stream("GET", f"http://127.0.0.1:{port}/sse"),
            second_read_started=second_read_started,
            reader_exited=reader_exited,
        )
        wrappers.append(wrapper)
        return wrapper

    try:
        stream = relay_llm.stream(
            {"model": "test-model", "messages": []},
            open_stream,
            session_id="session-socket-shutdown",
            name="deepseek",
            model_name="deepseek-test",
            finalizer=lambda: {"content": ""},
            metadata={"api_mode": "bedrock_converse", "api_request_id": "req-close-stalled"},
        )
        assert next(stream) == {"delta": '{"delta": "first"}'}
        assert second_read_started.wait(5.0), "prefetch reader never entered second read"
        assert not reader_exited.is_set()

        stream.close()

        assert reader_exited.wait(2.0), "blocked httpcore reader thread did not unwind on stream.close()"
        assert wrappers[0].close_calls == 1
        assert wrappers[0].close_saw_reader_exited == [True]
        assert stream._raw_stream_resource is None
    finally:
        stop_server.set()
        server_thread.join(timeout=2.0)
        client.close()


def test_relay_error_mid_stream_shuts_down_blocked_provider_socket(relay_turn):
    """If Relay fails mid-stream while a prefetched read is blocked on the provider socket,
    ManagedLlmStream must shut down the socket so the worker thread does not outlive the attempt."""
    relay, _turn = relay_turn
    port, stop_server, _sent, server_thread = _start_stalling_sse_server()
    second_read_started = threading.Event()
    reader_exited = threading.Event()
    wrappers: list[_HttpxStreamWrapper] = []
    client = httpx.Client(timeout=httpx.Timeout(connect=5.0, read=60.0, write=5.0, pool=5.0))

    def fail_after_first_chunk(_name, request, _context, next_call):
        async def generate():
            upstream = await next_call(request)
            first = await anext(upstream)
            yield first
            raise RuntimeError("relay interceptor failed mid-stream")

        return generate()

    def open_stream(_request):
        wrapper = _HttpxStreamWrapper(
            client.stream("GET", f"http://127.0.0.1:{port}/sse"),
            second_read_started=second_read_started,
            reader_exited=reader_exited,
        )
        wrappers.append(wrapper)
        return wrapper

    relay.intercepts.register_llm_stream_execution(
        "hermes-test-socket-shutdown-error",
        1,
        fail_after_first_chunk,
    )
    try:
        stream = relay_llm.stream(
            {"model": "test-model", "messages": []},
            open_stream,
            session_id="session-socket-shutdown",
            name="deepseek",
            model_name="deepseek-test",
            finalizer=lambda: {"content": ""},
            metadata={"api_mode": "bedrock_converse", "api_request_id": "req-relay-error"},
        )
        assert next(stream) == {"delta": '{"delta": "first"}'}
        assert second_read_started.wait(5.0), "prefetch reader never entered second read"

        with pytest.raises(RuntimeError, match="relay interceptor failed mid-stream"):
            next(stream)

        assert reader_exited.wait(2.0), "blocked httpcore reader thread did not unwind on Relay failure"
        assert wrappers[0].close_calls == 1
        assert wrappers[0].close_saw_reader_exited == [True]
    finally:
        relay.intercepts.deregister_llm_stream_execution("hermes-test-socket-shutdown-error")
        stop_server.set()
        server_thread.join(timeout=2.0)
        client.close()


def test_clean_stream_exhaustion_does_not_shutdown_keepalive_socket(relay_turn):
    """A stream that finishes cleanly must not shut down its socket, preserving HTTP keep-alive."""
    del relay_turn
    shutdown_calls: list[int] = []

    class SpySocket:
        def settimeout(self, _timeout):
            pass

        def shutdown(self, how):
            shutdown_calls.append(how)

    class CleanStream:
        def __init__(self):
            self.response = SimpleNamespace(extensions={"network_stream": SimpleNamespace(_sock=SpySocket())})
            self.close_calls = 0

        def __iter__(self):
            yield {"delta": "a"}
            yield {"delta": "b"}

        def close(self):
            self.close_calls += 1

    raw = CleanStream()
    stream = relay_llm.stream(
        {"model": "test-model", "messages": []},
        lambda _request: raw,
        session_id="session-socket-shutdown",
        name="test-provider",
        model_name="test-model",
        finalizer=lambda: {"content": "ab"},
        metadata={"api_mode": "bedrock_converse", "api_request_id": "req-clean-keepalive"},
    )

    assert list(stream) == [{"delta": "a"}, {"delta": "b"}]
    assert raw.close_calls == 1
    assert shutdown_calls == []


def test_cleanup_skips_raw_close_when_socket_reader_fails_to_unwind(relay_turn, monkeypatch):
    """If a reader thread still holds the socket after shutdown(SHUT_RDWR) and the unwind grace
    expires, raw_stream.close() must be skipped so we never recycle a live TLS socket FD."""
    del relay_turn
    monkeypatch.setattr(relay_llm, "_READER_UNWIND_TIMEOUT", 0.05)
    shutdown_calls: list[int] = []
    entered_second = threading.Event()
    release_second = threading.Event()

    class UnresponsiveSpySocket:
        def settimeout(self, _timeout):
            pass

        def shutdown(self, how):
            shutdown_calls.append(how)

    class StuckStream:
        def __init__(self):
            self.response = SimpleNamespace(
                extensions={"network_stream": SimpleNamespace(_sock=UnresponsiveSpySocket())}
            )
            self.close_calls = 0

        def __iter__(self):
            yield {"delta": "first"}
            entered_second.set()
            release_second.wait(5.0)

        def close(self):
            self.close_calls += 1

    raw = StuckStream()
    try:
        stream = relay_llm.stream(
            {"model": "test-model", "messages": []},
            lambda _request: raw,
            session_id="session-socket-shutdown",
            name="test-provider",
            model_name="test-model",
            finalizer=lambda: {"content": ""},
            metadata={"api_mode": "bedrock_converse", "api_request_id": "req-stuck-fd"},
        )
        assert next(stream) == {"delta": "first"}
        assert entered_second.wait(5.0)

        stream.close()

        assert socket.SHUT_RDWR in shutdown_calls
        assert raw.close_calls == 0
    finally:
        release_second.set()


def test_socket_from_raw_stream_checks_response_and_direct_stream():
    """Socket extraction supports SDK streams (.response), direct httpx responses, and plain iterators."""
    sock_a = object()
    sock_b = object()
    sdk_stream = SimpleNamespace(
        response=SimpleNamespace(extensions={"network_stream": SimpleNamespace(_sock=sock_a)})
    )
    direct_response = SimpleNamespace(extensions={"network_stream": SimpleNamespace(_sock=sock_b)})

    assert relay_llm._socket_from_raw_stream(sdk_stream) is sock_a
    assert relay_llm._socket_from_raw_stream(direct_response) is sock_b
    assert relay_llm._socket_from_raw_stream(iter(())) is None
    assert relay_llm._socket_from_raw_stream(None) is None
