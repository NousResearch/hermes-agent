"""Unit tests for the loopback pre-flight guard (t_3a215aa5).

Covers the health probe, the bounded wait, the local-runtime exception, and the
two call sites (stream attempt + non-streaming dispatch) so a refused local port
raises before any retry budget is spent.
"""

import socket
from types import SimpleNamespace
from typing import Any

import pytest

from agent import chat_completion_helpers as ch
from agent import local_runtime_health as h
from agent.local_runtime_health import (
    LocalRuntimeUnreachable,
    ProbeResult,
    ensure_local_runtime_reachable,
    is_loopback_endpoint,
    probe_local_runtime,
    wait_for_local_runtime,
)


class TestIsLoopbackEndpoint:
    @pytest.mark.parametrize(
        "url",
        [
            "http://localhost:3001/v1",
            "http://127.0.0.1:3001/v1",
            "https://[::1]:3001/v1",
            "http://localhost:80",
        ],
    )
    def test_loopback_urls(self, url):
        assert is_loopback_endpoint(url) is True

    @pytest.mark.parametrize(
        "url",
        [
            "https://api.openai.com/v1",
            "http://192.168.1.100:3001/v1",
            "http://10.0.0.5:3001/v1",
            "http://host.docker.internal:3001/v1",
            "http://localhost.evil.com:3001/v1",
            "ftp://localhost:3001/v1",
            "http://[::1",
            "",
            None,
            123,
            "not a url",
        ],
    )
    def test_non_loopback_urls(self, url):
        assert is_loopback_endpoint(url) is False


class TestProbeLocalRuntime:
    def test_connected_real_socket(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            port = server.getsockname()[1]
            # A completed handshake does not need accept(): the backlog holds it.
            assert (
                probe_local_runtime(f"http://127.0.0.1:{port}/v1")
                is ProbeResult.CONNECTED
            )

    def test_refused_real_socket(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            port = listener.getsockname()[1]
        # Port released; probe. If another process stole it, skip rather than flake.
        result = probe_local_runtime(f"http://127.0.0.1:{port}/v1")
        if result is ProbeResult.CONNECTED:
            pytest.skip("port was reused by another process")
        assert result is ProbeResult.REFUSED

    def test_refused_when_nothing_listens(self, monkeypatch):
        monkeypatch.setattr(
            h.socket,
            "create_connection",
            lambda *a, **k: (_ for _ in ()).throw(
                ConnectionRefusedError(111, "Connection refused")
            ),
        )
        assert probe_local_runtime("http://localhost:3001/v1") is ProbeResult.REFUSED

    def test_timeout_is_inconclusive(self, monkeypatch):
        monkeypatch.setattr(
            h.socket,
            "create_connection",
            lambda *a, **k: (_ for _ in ()).throw(TimeoutError("timed out")),
        )
        assert probe_local_runtime("http://localhost:3001/v1") is ProbeResult.TIMEOUT

    def test_os_error_is_inconclusive(self, monkeypatch):
        monkeypatch.setattr(
            h.socket,
            "create_connection",
            lambda *a, **k: (_ for _ in ()).throw(OSError("no route to host")),
        )
        assert probe_local_runtime("http://localhost:3001/v1") is ProbeResult.ERROR

    def test_non_string_is_error(self):
        not_a_url: Any = None
        assert probe_local_runtime(not_a_url) is ProbeResult.ERROR


class TestWaitForLocalRuntime:
    def test_recovers_on_second_attempt(self, monkeypatch):
        calls = []
        results = iter([ProbeResult.REFUSED, ProbeResult.CONNECTED])
        monkeypatch.setattr(
            h,
            "probe_local_runtime",
            lambda url, timeout_s: (calls.append(url), next(results))[1],
        )
        sleeps = []
        assert (
            wait_for_local_runtime("http://localhost:3001/v1", sleep=sleeps.append)
            is ProbeResult.CONNECTED
        )
        assert len(calls) == 2
        assert sleeps == [0.5]

    def test_gives_up_after_attempts_with_geometric_delays(self, monkeypatch):
        monkeypatch.setattr(
            h,
            "probe_local_runtime",
            lambda url, timeout_s: ProbeResult.REFUSED,
        )
        sleeps = []
        result = wait_for_local_runtime(
            "http://localhost:3001/v1",
            attempts=4,
            base_delay_s=0.5,
            max_delay_s=2.0,
            sleep=sleeps.append,
        )
        assert result is ProbeResult.REFUSED
        assert sleeps == [0.5, 1.0, 2.0]

    def test_single_attempt_never_sleeps(self, monkeypatch):
        monkeypatch.setattr(
            h, "probe_local_runtime", lambda url, timeout_s: ProbeResult.REFUSED
        )
        sleeps = []
        assert (
            wait_for_local_runtime(
                "http://localhost:3001/v1", attempts=1, sleep=sleeps.append
            )
            is ProbeResult.REFUSED
        )
        assert sleeps == []


class TestEnsureLocalRuntimeReachable:
    def test_raises_when_refused(self, monkeypatch):
        monkeypatch.setattr(
            h, "probe_local_runtime", lambda url, timeout_s: ProbeResult.REFUSED
        )
        agent = SimpleNamespace(
            base_url="http://localhost:3001/v1", provider="runtime-local"
        )
        with pytest.raises(LocalRuntimeUnreachable) as excinfo:
            ensure_local_runtime_reachable(agent, attempts=1)
        message = str(excinfo.value)
        assert "localhost:3001" in message
        assert isinstance(excinfo.value, ConnectionError)

    def test_no_op_for_remote_base_url(self, monkeypatch):
        calls = []

        def fake_probe(url, timeout_s):
            calls.append(url)
            return ProbeResult.CONNECTED

        monkeypatch.setattr(h, "probe_local_runtime", fake_probe)
        ensure_local_runtime_reachable(
            SimpleNamespace(base_url="https://api.openai.com/v1"), attempts=1
        )
        assert calls == []

    def test_no_op_when_inconclusive(self, monkeypatch):
        monkeypatch.setattr(
            h, "probe_local_runtime", lambda url, timeout_s: ProbeResult.TIMEOUT
        )
        # A timeout must NOT hard-fail: fallbacks must still run.
        ensure_local_runtime_reachable(
            SimpleNamespace(base_url="http://localhost:3001/v1", provider="runtime-local"), attempts=1
        )

    def test_no_op_when_os_error(self, monkeypatch):
        monkeypatch.setattr(
            h, "probe_local_runtime", lambda url, timeout_s: ProbeResult.ERROR
        )
        ensure_local_runtime_reachable(
            SimpleNamespace(base_url="http://localhost:3001/v1", provider="runtime-local"), attempts=1
        )

    def test_no_probe_for_non_runtime_provider(self, monkeypatch):
        calls = []

        def spy(url, timeout_s):
            calls.append(url)
            return ProbeResult.REFUSED

        monkeypatch.setattr(h, "probe_local_runtime", spy)
        ensure_local_runtime_reachable(
            SimpleNamespace(base_url="http://localhost:3001/v1", provider="openai"),
            attempts=1,
        )
        assert calls == []

    def test_no_op_when_connected(self, monkeypatch):
        monkeypatch.setattr(
            h, "probe_local_runtime", lambda url, timeout_s: ProbeResult.CONNECTED
        )
        ensure_local_runtime_reachable(
            SimpleNamespace(base_url="http://localhost:3001/v1", provider="runtime-local"), attempts=1
        )

    def test_raises_against_real_closed_port(self):
        # Real loopback: bind, close, then probe through the real call path.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            port = listener.getsockname()[1]
        agent = SimpleNamespace(
            base_url=f"http://127.0.0.1:{port}/v1", provider="runtime-local"
        )
        try:
            ensure_local_runtime_reachable(agent, attempts=2, base_delay_s=0.01)
        except LocalRuntimeUnreachable:
            pass
        else:
            # If another process grabbed the port, the pre-flight correctly proceeded.
            pytest.skip("port was reused by another process")


class _FakeAgent:
    def __init__(self, base_url, api_mode="chat_completions", provider="runtime-local"):
        self.base_url = base_url
        self.api_mode = api_mode
        self.provider = provider


class TestCallSiteWiring:
    def test_stream_attempt_preflights_before_creating_client(self, monkeypatch):
        monkeypatch.setattr(
            h, "wait_for_local_runtime", lambda *a, **k: ProbeResult.REFUSED
        )
        call = object.__new__(ch._StreamingCall)
        call.agent = _FakeAgent("http://localhost:3001/v1")
        with pytest.raises(LocalRuntimeUnreachable):
            call._open_chat_stream({"model": "auto"})
        # No client was created/replaced when the pre-flight refused.

    def test_dispatch_nonstreaming_preflights(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            ch,
            "ensure_local_runtime_reachable",
            lambda agent: seen.append(agent.base_url),
        )
        monkeypatch.setattr(
            ch, "bypass_chat_sdk_request_transform", lambda kwargs, client: kwargs
        )
        monkeypatch.setattr(
            ch,
            "_chat_completion_capturing_headers",
            lambda agent, client, kwargs: "RESPONSE",
        )
        agent = _FakeAgent("http://localhost:3001/v1")
        assert (
            ch._dispatch_nonstreaming_api_request(
                agent, {"model": "m"}, make_client=lambda *a, **k: "CLIENT"
            )
            == "RESPONSE"
        )
        assert seen == ["http://localhost:3001/v1"]

    def test_dispatch_nonstreaming_raises_before_client_creation(self, monkeypatch):
        monkeypatch.setattr(
            h, "wait_for_local_runtime", lambda *a, **k: ProbeResult.REFUSED
        )
        created = []
        agent = _FakeAgent("http://localhost:3001/v1")
        with pytest.raises(LocalRuntimeUnreachable):
            ch._dispatch_nonstreaming_api_request(
                agent, {"model": "m"}, make_client=lambda *a, **k: created.append(1)
            )
        assert created == []

    def test_dispatch_nonstreaming_remote_is_not_preflighted(self, monkeypatch):
        def boom(*args, **kwargs):
            raise AssertionError("must not probe a remote base URL")

        monkeypatch.setattr(h, "wait_for_local_runtime", boom)
        monkeypatch.setattr(
            ch, "bypass_chat_sdk_request_transform", lambda kwargs, client: kwargs
        )
        monkeypatch.setattr(
            ch,
            "_chat_completion_capturing_headers",
            lambda agent, client, kwargs: "RESPONSE",
        )
        agent = _FakeAgent("https://api.openai.com/v1")
        assert (
            ch._dispatch_nonstreaming_api_request(
                agent, {"model": "m"}, make_client=lambda *a, **k: "CLIENT"
            )
            == "RESPONSE"
        )

    def test_ensure_noop_for_non_string_base_url(self):
        # A malformed agent object must not turn the pre-flight into a hard failure.
        ensure_local_runtime_reachable(SimpleNamespace(base_url=None))
        ensure_local_runtime_reachable(SimpleNamespace(base_url=123))


class TestStreamErrorNoNestedRetry:
    def test_local_runtime_unreachable_is_not_retried_inside_stream_attempt(self):
        retries = []
        call = object.__new__(ch._StreamingCall)
        call._request_cancelled = {"value": False}
        call.result = {}
        call._quiet = lambda fn, *args, **kwargs: None
        call.agent = SimpleNamespace(
            _buffer_status=lambda msg: None, base_url="http://localhost:3001/v1"
        )
        call._retry_after_drop = lambda *a, **k: retries.append((a, k))
        assert (
            call._handle_stream_error(ch.LocalRuntimeUnreachable("down"), 0, 2) is False
        )
        assert retries == []
        assert isinstance(call.result["error"], ch.LocalRuntimeUnreachable)
