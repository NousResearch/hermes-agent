"""Model-metadata probes have a total wall-clock bound, not just per-op httpx timeouts.

Probes run inside requests (a new session resolves its context window through them), so a
``/models`` body that trickles in under the read timeout must not hold the caller.
"""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import agent.model_metadata as mm
import agent.model_metadata_http as http


class _Trickle(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "1000000")
            self.end_headers()
            for _ in range(80):  # ~8 s of one byte per 0.1 s: far under any per-read timeout
                self.wfile.write(b" ")
                self.wfile.flush()
                if self.server.stop.wait(0.1):
                    return
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture
def trickling_endpoint(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Trickle)
    server.stop = threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(http, "TOTAL_DEADLINE_S", 0.5, raising=False)
    yield f"http://127.0.0.1:{server.server_port}"
    server.stop.set()
    server.shutdown()
    server.server_close()


def test_endpoint_models_probe_on_a_trickling_server_returns_within_the_deadline(trickling_endpoint, monkeypatch):
    monkeypatch.setattr(mm, "is_local_endpoint", lambda _url: False)  # remote shape: /models probes only
    started = time.monotonic()
    assert mm.fetch_endpoint_model_metadata(trickling_endpoint + "/v1", force_refresh=True) == {}
    # Two candidates (/v1 and bare), each capped: well under the ~8 s the body takes to arrive.
    assert time.monotonic() - started < 3.0


def test_timed_out_probe_closes_its_client_once_in_the_worker_after_it_unwinds(monkeypatch):
    """On expiry the abandoned worker still owns the pooled TLS sockets.

    Closing the client from the caller's thread releases those raw fds while the worker's
    OpenSSL BIO still caches the integers; the kernel recycles one into the next open() in
    the process and the worker's next TLS write lands in that file (auth.json, a SessionDB).
    The caller may only shutdown() the sockets and leave close() to the worker's own finally.
    """
    import httpx

    from agent.deadline import DeadlineExpired

    worker_release = threading.Event()
    closed = threading.Event()
    close_calls = []

    class _StalledResponse:
        is_success = False

        def close(self):
            pass

    class _Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()
            return False

        def build_request(self, *args, **kwargs):
            return object()

        def send(self, *args, **kwargs):
            close_calls.append(("send", threading.get_ident()))
            worker_release.wait(5)
            return _StalledResponse()

        def close(self):
            close_calls.append(("close", threading.get_ident()))
            closed.set()

    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(http, "TOTAL_DEADLINE_S", 0.2, raising=False)

    with pytest.raises(DeadlineExpired):
        with http.stream("https://models.example.invalid/models"):
            pass

    assert not closed.is_set(), "client closed while the abandoned worker still owned its sockets"
    worker_release.set()
    assert closed.wait(2.0), "client was never closed after the worker unwound"
    closes = [tid for kind, tid in close_calls if kind == "close"]
    worker = next(tid for kind, tid in close_calls if kind == "send")
    assert len(closes) == 1, "the pool must be closed exactly once"
    assert closes[0] == worker, "the owning worker thread must do the deferred close"


def test_caller_interruption_does_not_close_the_client_under_the_worker(monkeypatch):
    """A caller-side interruption (SIGINT / cancellation) unwinds stream() before the worker ends.

    run_bounded_sync's own deadline path is not the only way out: an interrupt raised in the
    caller leaves fetch() in flight, so the except branch must defer the close exactly like
    the deadline branch instead of closing the pool under the worker.
    """
    import httpx

    from agent import deadline

    worker_release = threading.Event()
    worker_started = threading.Event()
    closed = threading.Event()
    close_calls = []

    class _StalledResponse:
        is_success = False

        def close(self):
            pass

    class _Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()
            return False

        def build_request(self, *args, **kwargs):
            return object()

        def send(self, *args, **kwargs):
            close_calls.append(("send", threading.get_ident()))
            worker_started.set()
            worker_release.wait(5)
            return _StalledResponse()

        def close(self):
            close_calls.append(("close", threading.get_ident()))
            closed.set()

    def _interrupted(fn, timeout, *, label=""):
        threading.Thread(target=fn, daemon=True).start()
        assert worker_started.wait(2.0)
        raise KeyboardInterrupt  # the worker is still inside send()

    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(deadline, "run_bounded_sync", _interrupted)

    with pytest.raises(KeyboardInterrupt):
        with http.stream("https://models.example.invalid/models"):
            pass

    assert not closed.is_set(), "interrupted caller closed the pool under the live worker"
    worker_release.set()
    assert closed.wait(2.0), "client was never closed after the worker unwound"
    closes = [tid for kind, tid in close_calls if kind == "close"]
    worker = next(tid for kind, tid in close_calls if kind == "send")
    assert len(closes) == 1
    assert closes[0] == worker, "the owning worker thread must do the deferred close"


def test_deadline_reported_after_the_worker_finished_closes_once_from_the_caller(monkeypatch):
    """Worker finished but the deadline still expired: closing from the caller is safe then."""
    import httpx

    from agent import deadline

    close_calls = []
    worker_finished = threading.Event()

    class _Response:
        is_success = False

        def close(self):
            pass

    class _Client:
        def __init__(self, **kwargs):
            pass

        def build_request(self, *args, **kwargs):
            return object()

        def send(self, *args, **kwargs):
            return _Response()

        def close(self):
            close_calls.append(threading.get_ident())

    def _finished_then_timeout(fn, timeout, *, label=""):
        runner = threading.Thread(target=lambda: (fn(), worker_finished.set()))
        runner.start()
        runner.join(2.0)
        assert worker_finished.is_set()
        return deadline.BoundedResult(
            timed_out=True, value=None, elapsed_s=0.1, timeout_s=timeout, label=label)

    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(deadline, "run_bounded_sync", _finished_then_timeout)

    with pytest.raises(deadline.DeadlineExpired):
        with http.stream("https://models.example.invalid/models"):
            pass

    assert len(close_calls) == 1, "the pool must be closed exactly once"
    assert close_calls[0] == threading.get_ident(), "worker finished, so the caller closes"


def test_abandoned_worker_finishes_response_cleanup_before_the_pool_can_be_closed(monkeypatch):
    """Cleanup ownership is handed off atomically: the caller must never close the pool while
    the abandoned worker is still releasing its response (a blocking response.close() shows it).

    The hook below wakes the worker the instant the probe is marked abandoned and delays the
    caller's post-flag check, which is exactly the window the ordering must close.
    """
    import httpx

    from agent.deadline import DeadlineExpired

    worker_release = threading.Event()
    response_close_gate = threading.Event()
    response_close_entered = threading.Event()
    client_closed = threading.Event()
    own_events = {id(worker_release), id(response_close_gate), id(response_close_entered),
                  id(client_closed)}
    order = []

    class _BlockingResponse:
        is_success = True

        def read(self):
            worker_release.wait(5)
            return b""

        def close(self):
            order.append("response_close_entered")
            response_close_entered.set()
            response_close_gate.wait(5)
            order.append("response_close_done")

    class _Client:
        def __init__(self, **kwargs):
            pass

        def build_request(self, *args, **kwargs):
            return object()

        def send(self, *args, **kwargs):
            return _BlockingResponse()

        def close(self):
            order.append("client_close")
            client_closed.set()

    real_event = threading.Event
    main_tid = threading.get_ident()

    class _HookedEvent(real_event):
        def set(self):
            super().set()
            if id(self) not in own_events and threading.get_ident() == main_tid:
                worker_release.set()  # wake the stuck worker the moment the flag lands
                # Hold the caller here until the worker is inside response.close(): that is
                # the exact gap the ordering has to survive, without a wall-clock sleep.
                response_close_entered.wait(2.0)

    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(http, "TOTAL_DEADLINE_S", 0.2, raising=False)
    monkeypatch.setattr(http.threading, "Event", _HookedEvent)

    with pytest.raises(DeadlineExpired):
        with http.stream("https://models.example.invalid/models"):
            pass

    assert not client_closed.is_set(), "client closed while the abandoned worker was still reading"
    assert response_close_entered.wait(2.0), "the worker never began releasing its response"
    assert not client_closed.is_set(), (
        "client closed while the worker was still releasing its response"
    )
    response_close_gate.set()
    assert client_closed.wait(2.0)
    assert order == ["response_close_entered", "response_close_done", "client_close"]
