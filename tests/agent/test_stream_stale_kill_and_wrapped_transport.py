"""Stale-stream kill attribution and plugin-wrapped transport __cause__ handling (#175903)."""

from __future__ import annotations

import ssl
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from agent import chat_completion_helpers as cch
from agent.chat_completion_stream_monitor import StreamStaleKilled
from agent.error_classifier import FailoverReason, classify_api_error
from agent.retry_utils import iter_explicit_causes
from agent.stream_diag import connect_exhausted_notice
from agent.stream_max_lifetime import StreamLifetimeExceeded


class _PluginStreamError(Exception):
    """Stand-in for a provider-plugin wrapper such as google.native_adapter.GeminiAPIError."""

    def __init__(self, message: str, *, code: str = "gemini_stream_error", status_code: int | None = None):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _wrap_cause(cause: BaseException, *, status_code: int | None = None) -> _PluginStreamError:
    try:
        try:
            raise cause
        except BaseException as exc:
            raise _PluginStreamError(f"Gemini streaming request failed: {exc}", status_code=status_code) from exc
    except _PluginStreamError as wrapped:
        return wrapped


def _wrap_context_only(context_exc: BaseException) -> _PluginStreamError:
    """Implicit __context__ without explicit `from` chaining."""
    try:
        try:
            raise context_exc
        except BaseException:
            raise _PluginStreamError("unrelated handler bug")
    except _PluginStreamError as wrapped:
        return wrapped


def _bare_call(agent=None, *, attempt: int = 1):
    call = object.__new__(cch._StreamingCall)
    call.agent = agent or SimpleNamespace(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        _interrupt_requested=False,
        _stream_options_unsupported=False,
        _emit_stream_drop=MagicMock(),
        _log_stream_retry=MagicMock(),
        _buffer_diagnostic_status=MagicMock(),
        _retry_status_buffer=[],
        _is_provider_stream_parse_error=lambda _e: False,
        _warning_presentation_enabled=lambda: False,
        _fire_stream_delta=MagicMock(),
        _reset_stream_delivery_tracking=MagicMock(),
        _maybe_disable_streaming=MagicMock(),
    )
    call.api_kwargs = {"model": "gemini-4-neon"}
    call.result = {}
    call.clients = SimpleNamespace(diag={}, close_once=MagicMock())
    call._request_cancelled = {"value": False}
    call.deltas_were_sent = {"yes": False}
    call.first_delta_fired = {"done": False}
    call.provider_tool_in_flight = {"yes": False}
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": attempt, "cancelled": set()}
    call._attempt_stream_response = None
    call._stale_counted_attempts = set()
    call._stream_stale_timeout = 180.0
    call._cancel_current_stream_attempt = MagicMock()
    call._forget_invisible_deltas = MagicMock(return_value=False)
    call._unmask_server_error_with_nonstreaming = MagicMock(return_value=False)
    call._maybe_disable_streaming = MagicMock()
    call._quiet = lambda fn, *a, **kw: fn(*a, **kw)
    call.last_chunk_time = {"t": 0.0}
    return call


# ── Defect 1: stale-stream watchdog kill attribution ─────────────────────


def test_stale_kill_converts_woken_socket_error_and_preserves_cause():
    call = _bare_call(attempt=1)
    call._rearm_or_abandon_after_kill = MagicMock()
    call._count_stale_attempt = MagicMock()

    call._kill_stale_stream(185.0)
    assert call._stale_kill == (1, 185.0, 180.0)

    raw = httpx.ReadError("[Errno 32] Broken pipe")
    wrapped = _wrap_cause(raw)

    for woken in (raw, wrapped):
        converted = call._as_stale_kill_error(woken)
        assert isinstance(converted, StreamStaleKilled)
        assert isinstance(converted, TimeoutError)
        assert converted.__cause__ is woken
        assert "stalled for 185s" in str(converted)
        assert "180s" in str(converted)
        notice = connect_exhausted_notice(converted, attempts=2, base_url=call.agent.base_url)
        assert "stalled for 185s" in notice
        assert "endpoint looks unreachable" not in notice


def test_stale_kill_does_not_leak_across_attempts_or_mask_http_or_lifetime():
    call = _bare_call(attempt=1)
    call._stale_kill = (1, 185.0, 180.0)

    # HTTP-status error arriving right as the watchdog fired keeps its real status error.
    http_err = _PluginStreamError("rate limited", status_code=429)
    assert call._as_stale_kill_error(http_err) is http_err

    # StreamLifetimeExceeded already converted takes precedence.
    cap_err = StreamLifetimeExceeded(600.0, 600.0)
    assert call._as_stale_kill_error(cap_err) is cap_err

    # Next attempt is unaffected by attempt 1's stale kill.
    call.stream_attempt_state["current"] = 2
    next_err = httpx.ReadError("reset")
    assert call._as_stale_kill_error(next_err) is next_err


def test_stale_kill_surfaces_typed_error_on_exhaustion_and_retries_mid_tool_call():
    # Pre-delivery: honors max_retries, then surfaces StreamStaleKilled (with the socket
    # error as __cause__) instead of raw Broken pipe.
    call = _bare_call(attempt=1)
    call._stale_kill = (1, 181.0, 180.0)
    with patch.object(cch, "_wait_stream_retry_backoff", lambda *_a, **_kw: True):
        assert call._handle_stream_error(httpx.ReadError("[Errno 32] Broken pipe"), attempt=0, max_retries=1) is True
        assert call._handle_stream_error(httpx.ReadError("[Errno 32] Broken pipe"), attempt=1, max_retries=1) is False
    assert isinstance(call.result["error"], StreamStaleKilled)
    assert isinstance(call.result["error"].__cause__, httpx.ReadError)
    call.agent._log_stream_retry.assert_called_once()
    assert call.agent._log_stream_retry.call_args.kwargs["attempt"] == 2
    assert call.agent._log_stream_retry.call_args.kwargs["max_attempts"] == 2
    assert isinstance(call.agent._log_stream_retry.call_args.kwargs["error"], StreamStaleKilled)

    # Mid-tool-call stall: still transient and retried.
    mid = _bare_call(attempt=1)
    mid._stale_kill = (1, 181.0, 180.0)
    mid.deltas_were_sent["yes"] = True
    mid._forget_invisible_deltas = MagicMock(return_value=True)
    with patch.object(cch, "_wait_stream_retry_backoff", lambda *_a, **_kw: True):
        assert mid._handle_stream_error(httpx.ReadError("[Errno 32] Broken pipe"), attempt=0, max_retries=2) is True


# ── Defect 2: explicit __cause__ chain for wrapped transport errors ──────


@pytest.mark.parametrize(
    ("cause", "expected_transport"),
    [
        (httpx.ReadError("[Errno 32] Broken pipe"), "connection"),
        (httpx.ReadTimeout(""), "timeout"),
        (httpx.ConnectTimeout(""), "timeout"),
        (httpx.RemoteProtocolError("peer closed connection"), "connection"),
    ],
)
def test_wrapped_statusless_transport_errors_classify_and_retry(cause, expected_transport):
    wrapped = _wrap_cause(cause)
    classified = classify_api_error(wrapped, provider="gemini", model="gemini-4-neon")
    assert classified.reason is FailoverReason.timeout
    assert classified.error_context.get("transport") == expected_transport

    # Inner stream loop treats status-less wrapped transport errors as transient.
    call = _bare_call(attempt=1)
    with patch.object(cch, "_wait_stream_retry_backoff", lambda *_a, **_kw: True):
        assert call._handle_stream_error(wrapped, attempt=0, max_retries=2) is True

    # Mid-tool-call retry also works for wrapped transport errors.
    mid = _bare_call(attempt=1)
    mid.deltas_were_sent["yes"] = True
    mid._forget_invisible_deltas = MagicMock(return_value=True)
    with patch.object(cch, "_wait_stream_retry_backoff", lambda *_a, **_kw: True):
        assert mid._handle_stream_error(wrapped, attempt=0, max_retries=2) is True


def test_wrapped_http_status_preserves_status_precedence():
    wrapped_429 = _wrap_cause(httpx.ReadError("[Errno 32] Broken pipe"), status_code=429)
    classified_429 = classify_api_error(wrapped_429, provider="gemini", model="gemini-4-neon")
    assert classified_429.reason is FailoverReason.rate_limit
    assert classified_429.status_code == 429

    wrapped_400 = _wrap_cause(httpx.ReadTimeout(""), status_code=400)
    classified_400 = classify_api_error(wrapped_400, provider="gemini", model="gemini-4-neon")
    assert classified_400.reason is FailoverReason.format_error
    assert classified_400.status_code == 400

    # Stream loop must NOT treat an HTTP-status wrapper as a transient transport error.
    call = _bare_call(attempt=1)
    assert call._handle_stream_error(wrapped_429, attempt=0, max_retries=2) is False
    assert call.result["error"] is wrapped_429


def test_implicit_context_is_not_followed_and_cycles_terminate():
    ctx_only = _wrap_context_only(httpx.ReadError("[Errno 32] Broken pipe"))
    assert ctx_only.__cause__ is None
    assert isinstance(ctx_only.__context__, httpx.ReadError)

    classified = classify_api_error(ctx_only, provider="gemini", model="gemini-4-neon")
    assert classified.reason is FailoverReason.unknown

    call = _bare_call(attempt=1)
    assert call._handle_stream_error(ctx_only, attempt=0, max_retries=2) is False
    assert call.result["error"] is ctx_only

    # Cycle safety in iter_explicit_causes.
    a = RuntimeError("a")
    b = RuntimeError("b")
    a.__cause__ = b
    b.__cause__ = a
    assert list(iter_explicit_causes(a)) == [a, b]


def test_wrapped_ssl_cert_verify_error_fails_fast_even_when_wrapper_hides_cause_text():
    for cause in (
        ssl.SSLCertVerificationError("self signed certificate"),
        httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"),
    ):
        try:
            try:
                raise cause
            except BaseException as exc:
                raise _PluginStreamError("Gemini streaming request failed") from exc
        except _PluginStreamError as wrapped:
            classified = classify_api_error(wrapped, provider="gemini", model="gemini-4-neon")
            assert classified.reason is FailoverReason.ssl_cert_verification
            assert classified.retryable is False
            call = _bare_call(attempt=1)
            call._stale_kill = (1, 185.0, 180.0)
            assert call._as_stale_kill_error(wrapped) is wrapped
            call._retry_after_drop = MagicMock()
            assert not call._handle_stream_error(wrapped, 0, 2)
            call._retry_after_drop.assert_not_called()
            assert call.result["error"] is wrapped


def test_explicit_cause_depth_limit_includes_the_outer_error():
    chain = [RuntimeError(str(i)) for i in range(6)]
    for i, wrapper in enumerate(chain[:-1]):
        wrapper.__cause__ = chain[i + 1]

    assert list(iter_explicit_causes(chain[0])) == chain[:5]
    assert list(iter_explicit_causes(chain[0], max_depth=2)) == chain[:2]


@pytest.mark.parametrize("held_receipt", [False, True], ids=["before-booking", "after-booking"])
def test_call_loop_stores_converted_stale_kill_error_on_retry_and_route_switch(monkeypatch, held_receipt):
    call = _bare_call(attempt=1)
    call.result = {"response": None, "error": None}
    call._stream_attempt = -1
    call._compat_retries = 0
    call._probe_error = None
    call._last_retry_error = None
    call._handoff = None
    call.worker = None
    call._start_stream_attempt = lambda: 1
    call._check_retry_dispatch_allowed = lambda: None
    call._close_managed_stream = lambda: None
    call._has_held_receipt = lambda: held_receipt
    call._book_owned_receipts = MagicMock()
    call._route_switched_under_request = lambda: not held_receipt or call._book_owned_receipts.called
    socket_error = httpx.ReadError("[Errno 32] Broken pipe")

    def _boom(_attempt_id):
        call._stale_kill = (1, 185.0, 180.0)
        raise socket_error

    call._call_wire = MagicMock(side_effect=_boom)
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")
    with (
        patch.object(cch, "_with_stream_emitters", lambda _agent, fn: fn()),
        patch.object(cch, "_wait_stream_retry_backoff", lambda *_a, **_kw: True),
    ):
        call._call()

    assert isinstance(call.result.get("error"), StreamStaleKilled)
    assert call.result["error"].__cause__ is socket_error
    call._call_wire.assert_called_once_with(1)
    assert call._handoff is None
    if held_receipt:
        call._book_owned_receipts.assert_called_once_with()
        assert call.result["error"] is call._last_retry_error
    else:
        call._book_owned_receipts.assert_not_called()


def test_threaded_retry_hands_off_converted_stale_kill_error(monkeypatch):
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")
    handoff = _bare_call(attempt=1)
    handoff.result = {"response": None, "error": None}
    handoff._stream_attempt = -1
    handoff._compat_retries = 0
    handoff._probe_error = None
    handoff._last_retry_error = None
    handoff._handoff = None
    handoff.worker = object()
    handoff._start_stream_attempt = lambda: 1
    handoff._check_retry_dispatch_allowed = lambda: None
    handoff._close_managed_stream = lambda: None
    handoff._has_held_receipt = lambda: True
    handoff._route_switched_under_request = lambda: False

    def _boom_handoff(_attempt_id):
        handoff._stale_kill = (1, 185.0, 180.0)
        raise httpx.ReadError("[Errno 32] Broken pipe")

    handoff._call_wire = _boom_handoff
    with (
        patch.object(cch, "_with_stream_emitters", lambda _agent, fn: fn()),
        patch.object(cch, "_wait_stream_retry_backoff", lambda *_a, **_kw: True),
    ):
        handoff._call()

    assert isinstance(handoff._last_retry_error, StreamStaleKilled)
    assert isinstance(handoff._handoff, StreamStaleKilled)
