"""A completed unmask-probe reply is booked once: by the loop when returned, else (interrupt or failed
replay after the probe) as a discarded receipt on the caller thread. Usage-less probes book nothing.
The probe is held under its own typed key naming the failed attempt, also across a caller handoff."""
import threading

import httpx
import openai
import pytest
from openai._models import construct_type
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk
from types import SimpleNamespace as NS

from agent.chat_completion_stream_monitor import ProbeReceiptKey
from tests.agent import test_run_agent_providers_streaming as streaming

agent, _mock_plugin_discovery = streaming.agent, streaming._mock_plugin_discovery  # shared fixtures
FULL = dict(prompt_tokens=17, completion_tokens=3, total_tokens=20)


def _usage(u):
    return construct_type(type_=ChatCompletionChunk, value=dict(
        id="c", created=1, object="chat.completion.chunk", model="test/model", choices=[], usage=u)).usage


@pytest.mark.parametrize("inline", [False, True], ids=["thread", "inline"])
@pytest.mark.parametrize("opening,probe_usage,replay,expect", [
    ("trailer", FULL, "interrupt", [2, 28, 5]),
    ("preopen", FULL, "interrupt", [1, 17, 3]),
    ("preopen", FULL, "raise", [1, 17, 3]),  # replay failed: the paid reply is discarded, not lost
    ("preopen", {}, "interrupt", [0, 0, 0]),  # empty probe usage: nothing invented
    ("preopen", dict(prompt_tokens=17, completion_tokens=-1), "interrupt", [0, 0, 0]),  # malformed
    ("trailer", FULL, "ok", [2, 28, 5]),  # returned: the loop books it, no duplicate
    ("preopen", FULL, "ok", [1, 17, 3]),
    ("preopen", None, "ok", [1, 0, 0]),  # usage-less returned reply: the loop's count only
], ids=["trailer_int", "preopen_int", "preopen_replay_fail", "empty_int", "malformed_int", "trailer_ok", "preopen_ok", "none_ok"])
def test_probe_reply_booked_once(agent, monkeypatch, inline, opening, probe_usage, replay, expect):
    import agent.chat_completion_helpers as h
    import agent.turn_usage as tu
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")
    monkeypatch.setattr(h, "should_use_direct_api_call", lambda a: inline)
    agent._stream_5xx_probe_ts = None
    caller, posts, booked_on = threading.current_thread(), [], []
    orig_record = tu.record_response_usage

    def record(a, r, **kw):
        booked_on.append(threading.current_thread() is caller)
        return orig_record(a, r, **kw)
    monkeypatch.setattr(tu, "record_response_usage", record)

    def stats():
        return [agent.session_api_calls, agent.session_prompt_tokens, agent.session_completion_tokens]

    def stream():
        yield construct_type(type_=ChatCompletionChunk, value=dict(id="c", created=1, object="chat.completion.chunk",
                             model="test/model", choices=[], usage=dict(prompt_tokens=11, completion_tokens=2, total_tokens=13)))
        yield NS(model="test/model", choices=[], error_type="503", error_message="busy")

    def create(**kw):
        posts.append(bool(kw.get("stream")))
        if kw.get("stream"):
            if opening == "preopen":
                raise openai.InternalServerError("opaque", response=httpx.Response(
                    500, request=httpx.Request("POST", "http://x.invalid")), body=None)
            return stream()
        r = streaming._mock_response(content="probe", finish_reason="stop")
        r.usage = None if probe_usage is None else _usage(probe_usage)
        return r
    agent.client.chat.completions.create.side_effect = create
    orig_replay, orig_hold, held_keys = h._StreamingCall._replay_final_response, h._StreamingCall._hold_receipt, []

    def hold(self, key, trailer):
        held_keys.append((key, self.stream_attempt_state["current"]))
        return orig_hold(self, key, trailer)
    monkeypatch.setattr(h._StreamingCall, "_hold_receipt", hold)

    def replay_hook(self, final):
        if replay == "interrupt":
            self.agent._interrupt_requested = True  # a stop arriving inside the replay callbacks
        elif replay == "raise":
            raise RuntimeError("replay failed")
        return orig_replay(self, final)
    monkeypatch.setattr(h._StreamingCall, "_replay_final_response", replay_hook)
    try:
        r = agent._interruptible_streaming_api_call({"model": "test/model", "messages": []})
        assert replay == "ok" and r.choices[0].message.content == "probe"
        tu.record_response_usage(agent, r, messages=[], api_call_count=1, api_duration=0.1,
                                 compression_attempts=0, max_compression_attempts=0)
    except (InterruptedError, openai.InternalServerError, RuntimeError):
        assert replay != "ok"
    assert posts == [True, False]  # no new request
    assert stats() == expect
    assert all(booked_on)  # every booking on the caller thread
    probe_keys = [(key, current) for key, current in held_keys if not isinstance(key, int)]
    assert [key for key, _ in probe_keys] == [ProbeReceiptKey(1)] == [ProbeReceiptKey(c) for _, c in probe_keys]


def test_inline_route_switch_during_receipt_booking_suppresses_retry(agent, monkeypatch):
    import agent.chat_completion_helpers as h

    agent.model = "test/model"
    agent.stream_delta_callback = lambda _t: None
    monkeypatch.setattr(h.time, "sleep", lambda _s: None)
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "1")
    attempts = []

    def _stream():
        attempts.append(agent.model)
        yield NS(choices=[], usage=_usage(FULL))
        raise httpx.ReadError("drop after trailer")

    agent.client.chat.completions.create.side_effect = lambda **kw: _stream()
    orig_book = h._StreamingCall._book_owned_receipts

    def _switch_during_book(self):
        orig_book(self)
        agent.model = "new/model"

    monkeypatch.setattr(h._StreamingCall, "_book_owned_receipts", _switch_during_book)
    call = h._StreamingCall(agent, {"model": "test/model", "messages": []}, None)
    call.worker = None  # inline mode
    call._call()
    assert attempts == ["test/model"]
    assert isinstance(call.result["error"], httpx.ReadError)
    assert [agent.session_api_calls, agent.session_prompt_tokens, agent.session_completion_tokens] == [1, 17, 3]


def test_deferred_unmask_probe_honors_interrupt_before_dispatch(agent, monkeypatch):
    import agent.chat_completion_helpers as h

    agent.model = "test/model"
    agent.stream_delta_callback = lambda _t: None
    dispatched = []
    monkeypatch.setattr(h._StreamingCall, "_issue_unmask_probe", lambda self, exc: dispatched.append(exc) or True)
    call = h._StreamingCall(agent, {"model": "test/model", "messages": []}, None)
    call._probe_error = openai.InternalServerError(
        "opaque", response=httpx.Response(500, request=httpx.Request("POST", "http://x.invalid")), body=None
    )
    agent._interrupt_requested = True
    call._call()
    assert dispatched == []
    assert isinstance(call.result["error"], InterruptedError)


def test_replacement_worker_revalidates_route_before_reopening(agent, monkeypatch):
    import agent.chat_completion_helpers as h

    agent.model = "old/model"
    agent.stream_delta_callback = lambda _t: None
    opens = []
    agent.client.chat.completions.create.side_effect = lambda **kw: opens.append((kw.get("model"), agent.model))
    call = h._StreamingCall(agent, {"model": "old/model", "messages": []}, None)
    orig_err = httpx.ReadError("drop")
    call._stream_attempt = 0  # replacement worker will increment to 1
    call._last_retry_error = orig_err
    agent.model = "new/model"
    call._call()
    assert opens == []
    assert call.result["error"] is orig_err


def test_replacement_worker_revalidates_route_after_stream_start_emitter(agent, monkeypatch):
    import agent.chat_completion_helpers as h

    agent.model = "old/model"
    agent.stream_delta_callback = lambda _t: None
    created = []
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: created.append(agent.model))

    def _switch_in_emitter(_agent, fn):
        agent.model = "new/model"
        return fn()

    monkeypatch.setattr(h, "_with_stream_emitters", _switch_in_emitter)
    call = h._StreamingCall(agent, {"model": "old/model", "messages": []}, None)
    orig_err = httpx.ReadError("drop")
    call._last_retry_error = orig_err
    call._call()
    assert created == []
    assert call.result["error"] is orig_err


def test_receiptless_5xx_probe_respects_route_switch_and_preserves_throttle(agent, monkeypatch):
    import agent.chat_completion_helpers as h

    agent.model = "old/model"
    agent.stream_delta_callback = lambda _t: None
    agent._stream_5xx_probe_ts = None
    dispatched = []
    monkeypatch.setattr(h._StreamingCall, "_issue_unmask_probe", lambda self, exc: dispatched.append(exc) or True)
    call = h._StreamingCall(agent, {"model": "old/model", "messages": []}, None)
    call.worker = None
    agent.model = "new/model"
    err = openai.InternalServerError(
        "opaque", response=httpx.Response(500, request=httpx.Request("POST", "http://x.invalid")), body=None
    )
    assert call._unmask_server_error_with_nonstreaming(err) is False
    assert dispatched == []
    assert agent._stream_5xx_probe_ts is None


def test_inline_unmask_probe_honors_request_cancelled_and_preserves_throttle(agent, monkeypatch):
    import agent.chat_completion_helpers as h

    agent.model = "test/model"
    agent.stream_delta_callback = lambda _t: None
    agent._stream_5xx_probe_ts = None
    dispatched = []
    monkeypatch.setattr(h._StreamingCall, "_issue_unmask_probe", lambda self, exc: dispatched.append(exc) or True)
    call = h._StreamingCall(agent, {"model": "test/model", "messages": []}, None)
    call.worker = None
    attempt_id = call._start_stream_attempt()
    call._hold_receipt(attempt_id, NS(usage=_usage(FULL)))
    orig_book = call._book_owned_receipts

    def _cancel_during_book():
        orig_book()
        call._request_cancelled["value"] = True

    call._book_owned_receipts = _cancel_during_book
    err = openai.InternalServerError(
        "opaque", response=httpx.Response(500, request=httpx.Request("POST", "http://x.invalid")), body=None
    )
    assert call._unmask_server_error_with_nonstreaming(err) is False
    assert dispatched == []
    assert agent._stream_5xx_probe_ts is None


@pytest.mark.parametrize("mode", ["cli", "cron"])
@pytest.mark.parametrize("trigger", ["route", "cancel"])
def test_nonstream_probe_worker_revalidates_before_client_creation(agent, monkeypatch, mode, trigger):
    import agent.chat_completion_helpers as h

    agent.platform = mode
    agent.model = "old/model"
    agent.stream_delta_callback = lambda _t: None
    agent._stream_5xx_probe_ts = None
    created = []
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: created.append(agent.model))

    orig_dispatch = h._dispatch_nonstreaming_api_request

    def _mutate_before_dispatch(a, kwargs, *, make_client, **extra):
        if trigger == "route":
            a.model = "new/model"
        else:
            call._request_cancelled["value"] = True
        return orig_dispatch(a, kwargs, make_client=make_client, **extra)

    monkeypatch.setattr(h, "_dispatch_nonstreaming_api_request", _mutate_before_dispatch)
    call = h._StreamingCall(agent, {"model": "old/model", "messages": []}, None)
    err = openai.InternalServerError(
        "opaque", response=httpx.Response(500, request=httpx.Request("POST", "http://x.invalid")), body=None
    )
    dead_clock = agent._api_timing = {"send": 1.0}
    if trigger == "route":
        assert call._issue_unmask_probe(err) is False
    else:
        with pytest.raises(InterruptedError):
            call._issue_unmask_probe(err)
    assert created == []
    assert agent._stream_5xx_probe_ts is None
    assert agent._api_timing is dead_clock  # never dispatched: no probe clock, no counted send


@pytest.mark.parametrize("mode", ["cli", "cron"])
def test_completed_probe_interrupted_before_wrapper_return_still_books_receipt(agent, monkeypatch, mode):
    import agent.chat_completion_helpers as h

    agent.platform = mode
    agent.model = "test/model"
    agent.stream_delta_callback = lambda _t: None
    agent._stream_5xx_probe_ts = None
    reply = NS(choices=[NS(message=NS(content="paid", reasoning_content=None))], usage=_usage(FULL))

    def _fake_create(**_kw):
        agent._interrupt_requested = True
        return reply

    fake_client = NS(chat=NS(completions=NS(create=_fake_create)), close=lambda: None)
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: fake_client)
    monkeypatch.setattr(agent, "_close_request_openai_client", lambda c, **kw: None)
    call = h._StreamingCall(agent, {"model": "test/model", "messages": []}, None)
    call._probe_receipt_key = ProbeReceiptKey(1)
    err = openai.InternalServerError(
        "opaque", response=httpx.Response(500, request=httpx.Request("POST", "http://x.invalid")), body=None
    )
    dead_clock = agent._api_timing = {"send": 1.0}
    with pytest.raises(InterruptedError):
        call._issue_unmask_probe(err)
    assert agent._api_timing is dead_clock  # sent, but a stop landed first: a newer attempt may own the clock
    assert call._has_held_receipt() is True
    call._book_owned_receipts()
    assert [agent.session_api_calls, agent.session_prompt_tokens, agent.session_completion_tokens] == [1, 17, 3]
    assert agent._stream_5xx_probe_ts is not None


@pytest.mark.parametrize("mode", ["cli", "cron"])
@pytest.mark.parametrize("trigger", ["route", "cancel"])
def test_probe_revalidates_after_client_construction_before_provider_send(agent, monkeypatch, mode, trigger):
    import agent.chat_completion_helpers as h

    agent.platform = mode
    agent.model = "old/model"
    agent.stream_delta_callback = lambda _t: None
    agent._stream_5xx_probe_ts = None
    sent = []

    def _create_client(**_kw):
        if trigger == "route":
            agent.model = "new/model"
        else:
            call._request_cancelled["value"] = True
        return NS(chat=NS(completions=NS(create=lambda **kw: sent.append(kw))), close=lambda: None)

    monkeypatch.setattr(agent, "_create_request_openai_client", _create_client)
    monkeypatch.setattr(agent, "_close_request_openai_client", lambda c, **kw: None)
    call = h._StreamingCall(agent, {"model": "old/model", "messages": []}, None)
    err = openai.InternalServerError(
        "opaque", response=httpx.Response(500, request=httpx.Request("POST", "http://x.invalid")), body=None
    )
    dead_clock = agent._api_timing = {"send": 1.0}
    if trigger == "route":
        assert call._issue_unmask_probe(err) is False
    else:
        with pytest.raises(InterruptedError):
            call._issue_unmask_probe(err)
    assert sent == []
    assert agent._stream_5xx_probe_ts is None
    assert agent._api_timing is dead_clock  # cancelled before the provider send: nothing timed


@pytest.mark.parametrize("mode", ["cli", "cron"])
def test_completed_object_stream_fallback_books_receipt_on_interrupt(agent, monkeypatch, mode):
    import agent.chat_completion_helpers as h

    agent.platform = mode
    agent.model = "test/model"
    agent.stream_delta_callback = lambda _t: None
    completed = NS(choices=[NS(message=NS(content="done", reasoning_content=None))], usage=_usage(FULL))

    def _create(**_kw):
        agent._interrupt_requested = True
        return completed

    agent.client.chat.completions.create.side_effect = _create
    with pytest.raises(InterruptedError):
        agent._interruptible_streaming_api_call({"model": "test/model", "messages": []})
    assert [agent.session_api_calls, agent.session_prompt_tokens, agent.session_completion_tokens] == [1, 17, 3]


def test_superseded_stream_attempt_during_client_construction_blocks_provider_send(agent, monkeypatch):
    import agent.chat_completion_helpers as h

    agent.model = "test/model"
    agent.stream_delta_callback = lambda _t: None
    sent = []
    call = h._StreamingCall(agent, {"model": "test/model", "messages": []}, None)
    attempt_id = call._start_stream_attempt()

    def _create_client(**_kw):
        call._cancel_current_stream_attempt("stale_stream_kill")
        return NS(chat=NS(completions=NS(create=lambda **kw: sent.append(kw))), close=lambda: None)

    monkeypatch.setattr(agent, "_create_request_openai_client", _create_client)
    monkeypatch.setattr(agent, "_close_request_openai_client", lambda c, **kw: None)
    with pytest.raises(httpx.RemoteProtocolError):
        call._active_stream_attempt_id = attempt_id
        call._open_chat_stream({"model": "test/model", "messages": [], "stream": True})
    assert sent == []


@pytest.mark.parametrize("pause_stage", ["factory", "transform"])
def test_timed_out_probe_worker_cannot_dispatch_or_stamp_throttle_after_watchdog_retirement(
    agent, monkeypatch, pause_stage
):
    import agent.chat_completion_helpers as h
    from agent.chat_completion_nonstream import _NonStreamRequest

    agent.platform = "cli"
    agent.model = "test/model"
    agent.stream_delta_callback = lambda _t: None
    agent._stream_5xx_probe_ts = None
    sent = []
    closed = []
    reached_stage = threading.Event()
    release_stage = threading.Event()
    orig_transform = h.bypass_chat_sdk_request_transform

    def _create_client(**_kw):
        if pause_stage == "factory":
            reached_stage.set()
            release_stage.wait(5.0)
        return NS(chat=NS(completions=NS(create=lambda **kw: sent.append(kw))), close=lambda: closed.append("close"))

    def _wrapped_transform(kwargs, client):
        if pause_stage == "transform":
            reached_stage.set()
            release_stage.wait(5.0)
        return orig_transform(kwargs, client)

    monkeypatch.setattr(agent, "_create_request_openai_client", _create_client)
    monkeypatch.setattr(agent, "_close_request_openai_client", lambda c, **kw: c.close())
    monkeypatch.setattr(h, "bypass_chat_sdk_request_transform", _wrapped_transform)
    orig_abort = _NonStreamRequest._abort_request
    orig_init = _NonStreamRequest.__init__

    def _init_with_fast_stale(self, a, kwargs):
        orig_init(self, a, kwargs)
        self.wd = NS(**{**vars(self.wd), "stale_timeout": 0.05})

    def _release_on_abort(self, reason):
        orig_abort(self, reason)
        release_stage.set()  # resume right after watchdog abort, during the 2s worker join

    monkeypatch.setattr(_NonStreamRequest, "__init__", _init_with_fast_stale)
    monkeypatch.setattr(_NonStreamRequest, "_abort_request", _release_on_abort)
    call = h._StreamingCall(agent, {"model": "test/model", "messages": []}, None)
    err = openai.InternalServerError(
        "opaque", response=httpx.Response(500, request=httpx.Request("POST", "http://x.invalid")), body=None
    )
    dead_clock = agent._api_timing = {"send": 1.0}
    assert call._issue_unmask_probe(err) is False
    assert reached_stage.is_set()
    assert sent == []
    assert agent._stream_5xx_probe_ts is None
    assert len(closed) == 1
    assert agent._api_timing is dead_clock  # the retired worker's late resume opens no clock


@pytest.mark.parametrize("mode", ["cli", "cron"], ids=["pool-dispatch", "inline-dispatch"])
def test_probe_clock_opens_at_its_send_and_is_owned_by_the_replaying_thread(agent, monkeypatch, mode):
    """The probe may be sent from a pool worker, but its replay runs here: the probe clock starts at the
    provider send and belongs to this thread, which already owned the dead stream's clock, so the replayed
    text stamps the probe's attempt."""
    import time
    import agent.chat_completion_helpers as h
    from agent import stream_diag

    agent.platform = mode
    agent.model = "test/model"
    agent.stream_delta_callback = lambda _t: None
    agent._stream_5xx_probe_ts = None
    sends = []

    def _create(**_kw):
        sends.append((threading.current_thread(), time.monotonic()))
        return NS(choices=[NS(message=NS(content="hi", reasoning_content=None))], usage=None)

    fake_client = NS(chat=NS(completions=NS(create=_create)), close=lambda: None)
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: fake_client)
    monkeypatch.setattr(agent, "_close_request_openai_client", lambda c, **kw: None)
    dead_clock = stream_diag.api_timing_owned_start(agent)  # the failed stream's attempt, opened on this thread
    call = h._StreamingCall(agent, {"model": "test/model", "messages": []}, None)
    err = openai.InternalServerError(
        "opaque", response=httpx.Response(500, request=httpx.Request("POST", "http://x.invalid")), body=None
    )
    before = time.monotonic()
    assert call._issue_unmask_probe(err) is True
    [(sender, sent_at)] = sends
    clock = agent._api_timing
    assert clock is not dead_clock and before <= clock["send"] <= sent_at
    assert clock.get("first_kind") == "text" and "first_kind" not in dead_clock
    assert (sender is threading.current_thread()) is (mode == "cron")


def test_interrupted_probe_handoff_does_not_block_on_wedged_worker_cleanup(agent, monkeypatch):
    import agent.chat_completion_helpers as h

    agent.platform = "cli"
    agent.model = "test/model"
    agent.stream_delta_callback = lambda _t: None
    agent._stream_5xx_probe_ts = None
    in_cleanup = threading.Event()
    release_cleanup = threading.Event()
    cleanup_returned = threading.Event()
    probe_dispatched = []
    err = openai.InternalServerError(
        "opaque", response=httpx.Response(503, request=httpx.Request("POST", "http://x.invalid")), body=None
    )

    def _create(**_kw):
        def _gen():
            yield NS(choices=[], usage=_usage(FULL), model="test/model")
            raise err

        return _gen()

    def _blocking_close(client, **_kw):
        in_cleanup.set()
        release_cleanup.wait(10.0)
        cleanup_returned.set()

    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: NS(chat=NS(completions=NS(create=_create)), close=lambda: None))
    monkeypatch.setattr(agent, "_close_request_openai_client", _blocking_close)
    monkeypatch.setattr(h, "interruptible_api_call", lambda *a, **kw: probe_dispatched.append(1))

    def _trigger_stop():
        assert in_cleanup.wait(5.0)
        agent._interrupt_requested = True

    stopper = threading.Thread(target=_trigger_stop, daemon=True)
    stopper.start()
    try:
        with pytest.raises(InterruptedError):
            agent._interruptible_streaming_api_call({"model": "test/model", "messages": []})
        # Returned while cleanup was STILL blocked (fails if worker.join() guard is reverted!).
        assert not cleanup_returned.is_set()
        assert [agent.session_api_calls, agent.session_prompt_tokens, agent.session_completion_tokens] == [1, 17, 3]
        assert probe_dispatched == []
        assert agent._stream_5xx_probe_ts is None
    finally:
        release_cleanup.set()
        stopper.join(5.0)


@pytest.mark.parametrize("failure_kind", ["probe_503", "transient_read_error"])
def test_unattended_wedged_handoff_cleanup_abandons_and_books_receipt(agent, monkeypatch, failure_kind):
    import agent.chat_completion_helpers as h

    agent.platform = "cli"
    agent.model = "test/model"
    agent.stream_delta_callback = lambda _t: None
    agent._stream_5xx_probe_ts = None
    in_cleanup = threading.Event()
    release_cleanup = threading.Event()
    cleanup_returned = threading.Event()
    probe_dispatched = []
    err = (
        openai.InternalServerError(
            "opaque", response=httpx.Response(503, request=httpx.Request("POST", "http://x.invalid")), body=None
        )
        if failure_kind == "probe_503"
        else httpx.ReadError("drop")
    )

    def _create(**_kw):
        def _gen():
            yield NS(choices=[], usage=_usage(FULL), model="test/model")
            raise err

        return _gen()

    def _blocking_close(client, **_kw):
        in_cleanup.set()
        release_cleanup.wait(10.0)
        cleanup_returned.set()

    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: NS(chat=NS(completions=NS(create=_create)), close=lambda: None))
    monkeypatch.setattr(agent, "_close_request_openai_client", _blocking_close)
    monkeypatch.setattr(h, "interruptible_api_call", lambda *a, **kw: probe_dispatched.append(1))
    call = h._StreamingCall(agent, {"model": "test/model", "messages": []}, None)
    monkeypatch.setattr(call, "_resolve_stale_timeout", lambda: setattr(call, "_stream_stale_timeout", 0.05))
    try:
        with pytest.raises(TimeoutError):
            call.run()
        assert in_cleanup.is_set()
        assert not cleanup_returned.is_set()
        assert [agent.session_api_calls, agent.session_prompt_tokens, agent.session_completion_tokens] == [1, 17, 3]
        assert probe_dispatched == []
        assert agent._stream_5xx_probe_ts is None
        worker = call.worker
    finally:
        release_cleanup.set()
    assert cleanup_returned.wait(5.0)
    assert worker is not None
    worker.join(5.0)
    assert not worker.is_alive()
    assert [agent.session_api_calls, agent.session_prompt_tokens, agent.session_completion_tokens] == [1, 17, 3]
    assert probe_dispatched == []
    assert agent._stream_5xx_probe_ts is None
