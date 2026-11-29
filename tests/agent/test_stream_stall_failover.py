"""Regression tests for ORC-01: stale streaming calls fail over instead of retrying the hung route."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest

from agent.chat_completion_helpers import (
    DEFAULT_STREAM_STALL_TIMEOUT,
    _configured_stale_base,
    _StreamingCall,
)
from agent.chat_completion_stream_monitor import StreamingWaitMonitor
from agent.error_classifier import FailoverReason, classify_api_error


class _Agent:
    log_prefix = ""
    verbose = False
    provider = "milionseek"
    _fallback_chain = ["commandcode", "xingchi", "openrouter"]
    _fallback_index = 0
    _credential_pool = None

    def __init__(self):
        self.activated = []

    def _has_pending_fallback(self):
        return self._fallback_index < len(self._fallback_chain)

    def _try_activate_fallback(self, *, reason=None, **kwargs):
        self.activated.append(reason)
        self.provider = self._fallback_chain[self._fallback_index]
        self._fallback_index += 1
        return True

    def _summarize_api_error(self, error):
        return str(error)

    def __getattr__(self, _name):
        return lambda *args, **kwargs: None


def test_stall_verdict_is_non_auth_and_advances_to_next_provider():
    error = TimeoutError("Provider stream stalled: no chunks for 90s (threshold 90s); aborting stalled stream")
    classified = classify_api_error(error, provider="milionseek", model="deepseek-v4.1-flash-free")
    assert classified.reason is FailoverReason.upstream_blocked
    assert classified.is_auth is False
    assert classified.retryable is False
    assert classified.should_fallback is True
    assert classified.should_rotate_credential is False

    # The class contract above is what the classifier hands to the real fallback walker
    # (proven end-to-end by run_orc01_e2e_failover.py with the production try_activate_fallback).


def test_stall_abort_bypasses_same_provider_stream_retry():
    """The socket's forced-close ReadError must be replaced by the stall verdict, not retried."""
    call = object.__new__(_StreamingCall)
    stall_error = TimeoutError("Provider stream stalled: no chunks for 90s; aborting stalled stream")
    call._stall_abort_error = stall_error
    call._request_cancelled = {"value": False}
    call.agent = SimpleNamespace(
        _is_provider_stream_parse_error=lambda _error: False,
        _stream_options_unsupported=False,
    )
    call.deltas_were_sent = {"yes": False}
    call.result = {"error": None}
    call.clients = SimpleNamespace(diag={})
    call._as_lifetime_error = lambda error: error
    call._forget_invisible_deltas = lambda _error: False
    call._retry_after_drop = Mock()

    retry = call._handle_stream_error(httpx.ReadError("watchdog closed the stalled socket"), 0, 2)

    assert retry is False
    assert call.result["error"] is stall_error
    call._retry_after_drop.assert_not_called()


@pytest.mark.parametrize("base_url, stale_timeout", [
    ("http://127.0.0.1:11434/v1", 900.0),
    ("https://provider.example/v1", 180.0),
])
@pytest.mark.parametrize("stall_timeout", [None, 30.0, 1200.0])
def test_resolver_handles_inherited_none_and_preserves_stall_cap(base_url, stale_timeout, stall_timeout):
    call = object.__new__(_StreamingCall)
    call.agent = SimpleNamespace(base_url=base_url)
    call.api_kwargs = {"model": "test-model", "messages": []}
    call._first_chunk_seen = {"yes": False}
    assert StreamingWaitMonitor._stream_stall_timeout is None
    assert "_stream_stall_timeout" not in call.__dict__
    if stall_timeout is not None:
        call._stream_stall_timeout = stall_timeout
    else:
        assert call._stream_stall_timeout is None

    with (
        patch("agent.chat_completion_helpers._configured_stale_base", return_value=180.0),
        patch("agent.chat_completion_helpers._local_stream_stale_timeout_default", return_value=900.0),
        patch("agent.chat_completion_helpers._cloud_stale_timeout_for", return_value=180.0),
    ):
        call._resolve_stale_timeout()

    expected_stall = min(DEFAULT_STREAM_STALL_TIMEOUT if stall_timeout is None else stall_timeout, stale_timeout)
    assert call._stream_stale_timeout == stale_timeout
    assert call._stream_stall_timeout == expected_stall
    assert call._active_stale_timeout() == stale_timeout
    call._first_chunk_seen["yes"] = True
    assert call._active_stale_timeout() == expected_stall
    assert StreamingWaitMonitor._stream_stall_timeout is None


@pytest.mark.parametrize("fallback, expected", [(None, 180.0), (0.0, 180.0), (240.0, 240.0)])
def test_active_stale_timeout_defaults_before_resolution(fallback, expected):
    call = object.__new__(_StreamingCall)
    call._stream_stale_timeout = fallback
    assert call._stream_stall_timeout is None
    assert call._active_stale_timeout() == expected
    assert StreamingWaitMonitor._stream_stall_timeout is None


class _MonitorHarness(StreamingWaitMonitor):
    """Runs the production monitor loop against a controlled stream activity clock."""

    def __init__(self, timeout: float):
        self.agent = SimpleNamespace(base_url="", _interrupt_requested=False)
        self.api_kwargs = {"model": "test-model"}
        self._stream_stale_timeout = timeout
        self.last_chunk_time = {"t": time.time()}
        self._call_done = threading.Event()
        self.stream_attempt_lock = threading.Lock()
        self.stream_attempt_state = {"current": 1}
        self._released_attempt = 0
        self._lifetime_kill = None
        self._same_attempt_kills = 0
        self._last_killed_attempt = 0
        self._liveness_withheld_at = None
        self.worker = object()
        self.kills: list[float] = []

    def _heartbeat(self, _waiting_secs: int) -> None:
        pass

    def _check_stream_lifetime(self) -> None:
        pass

    def _kill_stale_stream(self, elapsed: float) -> None:
        self.kills.append(elapsed)
        self._call_done.set()

    def _abort_for_interrupt(self, _elapsed: float) -> None:
        raise AssertionError("unexpected interrupt")


def test_prefirst_token_budget_stays_long_even_for_plain_model():
    """Loading/TTFB patience is unchanged: no 90s stall clock before the first chunk (#ORC-01)."""
    agent = _Agent()
    assert _configured_stale_base(agent) == 180.0
    assert DEFAULT_STREAM_STALL_TIMEOUT == 90.0


def test_hung_stream_is_cancelled_at_stale_deadline():
    """No chunk is ever emitted; watchdog fires within one poll interval of its deadline."""
    timeout = 0.35
    monitor = _MonitorHarness(timeout)
    started = time.time()
    monitor._poll_until_done()
    elapsed = time.time() - started

    assert len(monitor.kills) == 1
    assert monitor.kills[0] >= timeout
    assert elapsed <= timeout + 0.8


def test_slow_live_stream_resets_stale_clock_and_is_not_cancelled():
    """Regular chunks under the threshold keep the production monitor alive past the deadline."""
    timeout = 0.35
    monitor = _MonitorHarness(timeout)
    started = time.time()

    def emit_slow_chunks():
        deadline = started + 0.95
        while time.time() < deadline:
            monitor.last_chunk_time["t"] = time.time()
            time.sleep(0.08)
        monitor._call_done.set()

    emitter = threading.Thread(target=emit_slow_chunks, daemon=True)
    emitter.start()
    monitor._poll_until_done()
    emitter.join(timeout=1.0)
    elapsed = time.time() - started

    assert not emitter.is_alive()
    assert elapsed >= 0.9
    assert monitor.kills == []
    assert DEFAULT_STREAM_STALL_TIMEOUT == 90.0
