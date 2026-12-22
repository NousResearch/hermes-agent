"""Streaming 5xx unmasking: the non-streaming probe surfaces the provider's real error.

Regression shape (AssemblyAI LLM Gateway, 2026-09): a gateway that validates requests
only on its non-streaming path returns an opaque ``500 something went wrong`` when
streaming the SAME request. _handle_stream_error must re-issue once non-streaming on a
pre-delta 5xx so the actionable 4xx (or a successful response) reaches the user instead
of three identical opaque 500s.

Gating invariants (from cross-vendor review):
- never after partial delivery, on non-5xx, or without an HTTP status
- one probe per 60s window on the AGENT (outer retries build fresh _StreamingCall
  instances, so an instance flag would re-probe every attempt)
- chat-completions wire only (adoption replays chat-completions shapes)
- probe success delivers for the turn WITHOUT latching _disable_streaming
  (a transient gateway 500 must not permanently disable streaming)
- the recovered delivery opens and closes its own stream pair (consumers must never
  see deltas after the failed attempt's terminal on_stream_end)
- user interrupts re-raise; never swallowed
"""
from types import SimpleNamespace

import pytest

from agent import chat_completion_helpers as h


def _make_call(api_kwargs, *, deltas_sent=False, api_mode="chat_completions"):
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent = SimpleNamespace(
        provider="custom", model="gpt-5.6-sol", api_mode=api_mode,
        _interrupt_requested=False,
        _is_provider_stream_parse_error=lambda e: False,
        _buffer_status=lambda text: call.buffered.append(text),
        _disable_streaming=False, _stream_5xx_probe_ts=None,
        _fire_stream_delta=lambda text: call.deltas.append(text),
    )
    call.buffered = []
    call.deltas = []
    call.first_delta_fired = {"done": True}
    call.on_first_delta = None
    call._stream_stale_timeout = 180.0
    call.api_kwargs = api_kwargs
    call.result = {"response": None, "error": None, "partial_tool_names": []}
    call.deltas_were_sent = {"yes": deltas_sent}
    call.provider_tool_in_flight = {"yes": False}
    call._request_cancelled = {"value": False}
    call.stream_attempt_lock = __import__("threading").Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_route = call._live_route()
    call._writer_token = None
    return call


class _StreamErr(Exception):
    """Stands in for the openai 5xx the stream path raises."""

    def __init__(self, status):
        super().__init__(f"Error code: {status} - something went wrong")
        self.status_code = status


class _ProbeErr(Exception):
    def __init__(self, status):
        super().__init__(f"Error code: {status} - real validation message")
        self.status_code = status


def _run_handle_stream_error(call, e):
    return call._handle_stream_error(e, attempt=2, max_retries=2)


def test_stream_5xx_probe_success_delivers_response_without_latch(monkeypatch):
    call = _make_call({"model": "m", "stream": True, "stream_options": {"x": 1}, "messages": []})
    seen_kwargs = []

    def fake_probe(agent, kwargs):
        seen_kwargs.append((kwargs, call._stream_stale_timeout))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", reasoning_content=None))])

    monkeypatch.setattr(h, "interruptible_api_call", fake_probe)

    handled = not _run_handle_stream_error(call, _StreamErr(500))

    assert handled
    assert call.result["response"] is not None
    assert call.result["error"] is None
    probe_kwargs, stale_during_probe = seen_kwargs[0]
    assert "stream" not in probe_kwargs and "stream_options" not in probe_kwargs
    assert call.deltas == ["ok"]
    # One-turn recovery: streaming is never latched off for the session.
    assert call.agent._disable_streaming is False
    # No chunks arrive during the probe: the stream monitor must not stale-kill it.
    assert stale_during_probe == float("inf") and call._stream_stale_timeout == 180.0
    assert call.buffered and "non-streaming retry succeeded" in call.buffered[0]


def test_stream_5xx_unmasked_by_probe_4xx(monkeypatch):
    call = _make_call({"model": "m", "messages": []})
    real = _ProbeErr(400)

    def fake_probe(agent, kwargs):
        raise real

    monkeypatch.setattr(h, "interruptible_api_call", fake_probe)

    handled = _run_handle_stream_error(call, _StreamErr(500))

    assert not handled  # loop stops, error propagates
    assert call.result["error"] is real  # the REAL validation error replaces the opaque 500
    assert call.result["response"] is None


def test_stream_5xx_probe_not_sent_once_request_cancelled(monkeypatch):
    """A request-local /stop known before the fallback buys no extra request."""
    call = _make_call({"model": "m", "messages": []})
    call._request_cancelled["value"] = True
    monkeypatch.setattr(h, "interruptible_api_call", lambda *a: pytest.fail("probe sent after cancellation"))

    assert call._unmask_server_error_with_nonstreaming(_StreamErr(500), 1) is False
    assert call.deltas == [] and call.agent._stream_5xx_probe_ts is None


@pytest.mark.parametrize("mode", ["live", "replay"])
def test_blocked_secondary_callback_still_publishes_attempt_local_receipt(mode):
    """When primary sink accepts text and secondary sink blocks, attempt-local delivery accounting
    must reflect accepted text BEFORE secondary unblocks, and must not duplicate after."""
    import threading
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    primary, secondary_entered, release_secondary = [], threading.Event(), threading.Event()
    agent.stream_delta_callback = primary.append
    agent._stream_callback = lambda _t: (secondary_entered.set(), release_secondary.wait(timeout=5))
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent, call.stream_attempt_lock = agent, threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled, call._delivered_text_parts, call._pending_reconnect_marker = {"value": False}, [], None
    call.result, call.provider_tool_in_flight, call.prompt_progress = {"partial_tool_names": []}, {"yes": False}, {"progress": None}
    call.first_delta_fired, call.on_first_delta, call.deltas_were_sent = {"done": True}, None, {"yes": False}
    call._quiet = lambda fn, *args: fn(*args)
    call._start_stream_attempt()
    resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer", reasoning_content=None, reasoning=None))])
    target = (lambda: (call._claim_attempt_writer(1), call._emit_text("answer"))) if mode == "live" else (lambda: call._replay_final_response(resp, stream_attempt_id=1))
    t = threading.Thread(target=target)
    t.start()
    try:
        assert secondary_entered.wait(timeout=5)
        assert primary == ["answer"] and call.deltas_were_sent["yes"] is True and call._delivered_visible_text() == "answer"
        # Simulate /stop cancelling and superseding the writer while secondary callback is still blocked:
        call._cancel_current_stream_attempt("interrupt")
        assert agent._current_streamed_assistant_text == "answer"
    finally:
        release_secondary.set()
    t.join(timeout=5)
    assert not t.is_alive() and call._delivered_visible_text() == "answer"
    assert agent._current_streamed_assistant_text == "answer"


@pytest.mark.parametrize("mode", ["live", "replay"])
@pytest.mark.parametrize("claim_replacement", [False, True])
def test_reentrant_delivery_cannot_steal_originating_attempt_receipt(mode, claim_replacement):
    """A synchronous reentrant _fire_stream_delta inside a primary callback (same writer or replacement)
    must never consume the outer emission's attempt-local receipt."""
    import threading
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    primary = []

    def _reentrant_cb(text):
        primary.append(text)
        if text == "original":
            if claim_replacement:
                agent._claim_stream_writer()
            agent._fire_stream_delta("nested")

    agent.stream_delta_callback = _reentrant_cb
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent, call.stream_attempt_lock = agent, threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled, call._delivered_text_parts, call._pending_reconnect_marker = {"value": False}, [], None
    call.result, call.provider_tool_in_flight, call.prompt_progress = {"partial_tool_names": []}, {"yes": False}, {"progress": None}
    call.first_delta_fired, call.on_first_delta, call.deltas_were_sent = {"done": True}, None, {"yes": False}
    call._quiet = lambda fn, *args: fn(*args)
    call._start_stream_attempt()
    if mode == "live":
        call._claim_attempt_writer(1)
        call._emit_text("original")
    else:
        resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="original", reasoning_content=None, reasoning=None))])
        call._replay_final_response(resp, stream_attempt_id=1)
    assert primary == ["original", "nested"]
    assert call._delivered_visible_text() == "original"


@pytest.mark.parametrize("mode", ["live", "replay"])
@pytest.mark.parametrize("claim_replacement", [False, True])
def test_cancel_between_primary_accept_and_shared_record_reconciles_history(mode, claim_replacement):
    """Cancellation between primary callback return and _record_streamed_assistant_text must
    reconcile accepted text into interrupt history when no replacement writer claimed the slate,
    and must leave replacement history untouched when a replacement writer did claim."""
    import threading
    from run_agent import AIAgent
    from agent.turn_api_call import handle_api_interrupt

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    primary, at_record, proceed = [], threading.Event(), threading.Event()
    orig_record = agent._record_streamed_assistant_text

    def _barrier_record(text, **kw):
        if text == "answer":
            at_record.set()
            proceed.wait(timeout=5)
        return orig_record(text, **kw)

    agent._record_streamed_assistant_text = _barrier_record
    agent.stream_delta_callback = primary.append
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent, call.stream_attempt_lock = agent, threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled, call._delivered_text_parts, call._pending_reconnect_marker = {"value": False}, [], None
    call.result, call.provider_tool_in_flight, call.prompt_progress = {"partial_tool_names": []}, {"yes": False}, {"progress": None}
    call.first_delta_fired, call.on_first_delta, call.deltas_were_sent = {"done": True}, None, {"yes": False}
    call._attempt_stream_response, call.clients = None, SimpleNamespace(close_once=lambda _r: None)
    call.worker, call._stale_counted_attempts, call._stream_stale_timeout = None, set(), None
    call._monitor_interrupted = {"yes": False}
    call._quiet = lambda fn, *args: fn(*args)
    call._start_stream_attempt()
    resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer", reasoning_content=None, reasoning=None))])
    target = (lambda: (call._claim_attempt_writer(1), call._emit_text("answer"))) if mode == "live" else (lambda: call._replay_final_response(resp, stream_attempt_id=1))
    t = threading.Thread(target=target)
    t.start()
    try:
        assert at_record.wait(timeout=5)
        call._abort_for_interrupt(0.2)
        if claim_replacement:
            agent._claim_stream_writer()
            agent._fire_stream_delta("replacement")
        # Consume interrupt BEFORE releasing the paused worker (Relay-disabled non-joining path):
        import time
        messages = []
        verdict = handle_api_interrupt(
            agent, _retry=SimpleNamespace(redirect_restart=False), thinking_spinner=None,
            messages=messages, conversation_history=[], api_start_time=time.monotonic(),
            interrupted=False, final_response="",
        )
        assert t.is_alive()
        if claim_replacement:
            assert verdict.final_response == "replacement" and messages[-1]["content"] == "replacement"
        else:
            assert verdict.final_response == "answer" and messages[-1]["content"] == "answer"
    finally:
        proceed.set()
    t.join(timeout=5)
    assert not t.is_alive()


def test_watchdog_abandonment_does_not_repopulate_reset_transcript_before_replacement_claim():
    """Watchdog abandonment sets _request_cancelled but must NOT authorize interrupt reconciliation:
    after the retry owner resets the transcript, a resuming abandoned worker must leave it empty."""
    import threading
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    in_cb, release_cb = threading.Event(), threading.Event()
    agent.stream_delta_callback = lambda _t: (in_cb.set(), release_cb.wait(timeout=5))
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent, call.stream_attempt_lock = agent, threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled, call._delivered_text_parts, call._pending_reconnect_marker = {"value": False}, [], None
    call.result, call.provider_tool_in_flight, call.prompt_progress = {"partial_tool_names": []}, {"yes": False}, {"progress": None}
    call.first_delta_fired, call.on_first_delta, call.deltas_were_sent = {"done": True}, None, {"yes": False}
    call._released_attempt, call._abandon_error, call._stale_counted_attempts = 0, None, set()
    call._attempt_stream_response, call.clients = None, SimpleNamespace(close_once=lambda _r: None)
    call.api_kwargs, call._same_attempt_kills, call._call_done = {"model": "test/model"}, 2, threading.Event()
    call._quiet = lambda fn, *args: fn(*args)
    call._start_stream_attempt()
    t = threading.Thread(target=lambda: (call._claim_attempt_writer(1), call._emit_text("old reply")))
    t.start()
    try:
        assert in_cb.wait(timeout=5)
        call._abandon_wedged_worker(12.0, 1, "stale_abandon")
        agent._reset_stream_delivery_tracking(discard_pending=True)
        assert agent._current_streamed_assistant_text == ""
    finally:
        release_cb.set()
    t.join(timeout=5)
    assert not t.is_alive()
    assert agent._current_streamed_assistant_text == ""


def test_suppressed_tool_text_preserves_inline_reasoning():
    """_route_suppressed_text must forward split <think> reasoning even when stream_delta_callback is absent."""
    import threading
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    reasoning = []
    agent.stream_delta_callback = None
    agent.reasoning_callback = reasoning.append
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent, call.stream_attempt_lock = agent, threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled, call._delivered_text_parts, call._pending_reconnect_marker = {"value": False}, [], None
    call.result, call.provider_tool_in_flight, call.prompt_progress = {"partial_tool_names": []}, {"yes": False}, {"progress": None}
    call.deltas_were_sent = {"yes": False}
    call._quiet = lambda fn, *args: fn(*args)
    call._start_stream_attempt()
    call._claim_attempt_writer(1)
    call._route_suppressed_text("<thi")
    call._route_suppressed_text("nk>working</think>reply")
    assert reasoning == ["working"]
