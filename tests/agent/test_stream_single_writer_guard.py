"""Regression tests for the best-effort single-writer fence accessors.

The streaming paths in ``chat_completion_helpers`` and ``codex_runtime`` reach
the #65991 single-writer fence through :mod:`agent.stream_single_writer` instead
of calling ``agent._claim_stream_writer()`` directly. That indirection exists so
an agent object that doesn't expose the fence (a version-skewed checkout, a
duck-typed agent, a test double) degrades to "no fence" rather than aborting the
whole turn with ``'AIAgent' object has no attribute '_claim_stream_writer'`` —
the exact AttributeError that killed a cron job.

These tests assert the fence's *contract*: it may drop a provably superseded
stream, but it must never fence (or crash) the sole legitimate writer.
"""

import run_agent
from agent.stream_single_writer import claim_stream_writer, stream_writer_is_current




class _RaisingFenceAgent:
    """An agent whose fence methods exist but blow up when called."""

    def _claim_stream_writer(self):
        raise RuntimeError("boom")

    def _stream_writer_is_current(self, token):
        raise RuntimeError("boom")


def _real_agent():
    """A real AIAgent without running the heavy __init__ (fields self-heal)."""
    return object.__new__(run_agent.AIAgent)








def test_claim_swallows_fence_exceptions():
    assert claim_stream_writer(_RaisingFenceAgent()) == 0




def test_real_agent_fence_still_supersedes_and_preserves_sole_writer():
    agent = _real_agent()

    first = claim_stream_writer(agent)
    assert first > 0
    # Sole writer so far — still current.
    assert stream_writer_is_current(agent, first) is True

    # A newer attempt claims the sink: the older token is now superseded, the
    # newer one is current. The fence drops only the provably stale writer.
    second = claim_stream_writer(agent)
    assert second > first
    assert stream_writer_is_current(agent, first) is False
    assert stream_writer_is_current(agent, second) is True


def test_admitted_claim_uses_declared_contract_once_and_legacy_claimer_checks_first():
    """No signature probing: an agent declaring ``_claim_stream_writer_admitted`` gets the gate (one call);
    a legacy zero-argument claimer is gated first and never invoked when refused."""
    from agent.stream_single_writer import REFUSED_WRITER_TOKEN

    gates = []

    class Declared:
        def _claim_stream_writer_admitted(self, admit):
            gates.append(admit())
            return 7

    legacy_calls = []

    class Legacy:
        def _claim_stream_writer(self):
            legacy_calls.append(1)
            return 3

    assert claim_stream_writer(Declared(), lambda: True) == 7 and gates == [True]
    assert claim_stream_writer(Legacy(), lambda: True) == 3 and legacy_calls == [1]
    assert claim_stream_writer(Legacy(), lambda: False) == REFUSED_WRITER_TOKEN and legacy_calls == [1]
    agent = _real_agent()
    assert claim_stream_writer(agent, lambda: False) == REFUSED_WRITER_TOKEN
    assert claim_stream_writer(agent, lambda: True) > 0

    from agent.stream_delivery import StreamDeliveryMixin

    class InheritedWrapper(StreamDeliveryMixin):  # overrides only the legacy claimer: it still runs, once
        def _claim_stream_writer(self):
            legacy_calls.append(2)
            return 77

    class ExplicitWrapper(InheritedWrapper):  # an explicit admitted override wins over the legacy one
        def _claim_stream_writer_admitted(self, admit):
            return 9 if admit() else REFUSED_WRITER_TOKEN

    assert claim_stream_writer(InheritedWrapper(), lambda: False) == REFUSED_WRITER_TOKEN and legacy_calls == [1]
    assert claim_stream_writer(InheritedWrapper(), lambda: True) == 77 and legacy_calls == [1, 2]
    assert claim_stream_writer(ExplicitWrapper(), lambda: True) == 9 and legacy_calls == [1, 2]


def test_model_switch_capture_gates_legacy_and_declared_contracts():
    import contextlib
    from types import SimpleNamespace
    from agent.rate_limit_credits import capture_model_switch_admitted

    def admission(ok):
        return contextlib.nullcontext(ok)

    seen = []
    legacy = SimpleNamespace(_capture_nous_model_switch=lambda r: seen.append(r))
    capture_model_switch_admitted(legacy, "refused", admission(False))
    capture_model_switch_admitted(legacy, "admitted", admission(True))
    declared = SimpleNamespace(_capture_nous_model_switch_admitted=lambda r, a: seen.append(("declared", r)),
                               _capture_nous_model_switch=lambda r: seen.append(("plain", r)))
    capture_model_switch_admitted(declared, "x", admission(True))
    assert seen == ["admitted", ("declared", "x")]

    from agent.rate_limit_credits import RateLimitCreditsMixin

    class InheritedWrapper(RateLimitCreditsMixin):  # overrides only the legacy capture: gated, then run once
        def _capture_nous_model_switch(self, response):
            seen.append(("legacy", response))

    capture_model_switch_admitted(InheritedWrapper(), "refused", admission(False))
    capture_model_switch_admitted(InheritedWrapper(), "allowed", admission(True))
    assert seen == ["admitted", ("declared", "x"), ("legacy", "allowed")]


def test_refused_writer_token_is_never_current_even_without_fence():
    from types import SimpleNamespace
    from agent.stream_single_writer import REFUSED_WRITER_TOKEN, stream_writer_is_current

    assert stream_writer_is_current(SimpleNamespace(), REFUSED_WRITER_TOKEN) is False


def test_turn_bind_retires_unclaimed_request_and_blocks_late_first_claim():
    import threading
    from types import SimpleNamespace
    from agent.stream_single_writer import (
        REFUSED_WRITER_TOKEN,
        capture_turn_generation,
        claim_writer_for_attempt,
        retire_stream_writer,
    )

    agent = _real_agent()
    old_call = SimpleNamespace(
        agent=agent,
        stream_attempt_lock=threading.Lock(),
        stream_attempt_state={"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0},
        _request_cancelled={"value": False},
        _turn_generation=capture_turn_generation(agent),
    )
    # Next turn binds before old_call ever claims a writer.
    retire_stream_writer(agent)
    new_token = agent._claim_stream_writer()
    assert claim_writer_for_attempt(old_call, 1) == REFUSED_WRITER_TOKEN
    assert agent._stream_writer_is_current(new_token) is True


def test_cancelled_preclaimed_replay_does_not_invoke_first_delta():
    import threading
    from types import SimpleNamespace
    from agent.chat_completion_helpers import _StreamingCall

    agent = _real_agent()
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": {1}, "discarded_chunks": 0, "discarded_bytes": 0}
    call._request_cancelled = {"value": True}
    call._writer_token = agent._claim_stream_writer()
    first_delta_calls = []
    call._fire_first_delta = lambda: first_delta_calls.append(1)

    final_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="stale", reasoning_content=None, reasoning=None))]
    )
    call._replay_final_response(final_response, 1)
    assert first_delta_calls == []


def test_inline_direct_api_call_restores_owner_tls_after_exception(monkeypatch):
    import threading
    from agent.chat_completion_helpers import direct_api_call

    agent = _real_agent()
    agent.api_mode = "codex_responses"
    agent.platform = "cron"
    agent.provider = "openai-codex"
    agent.model = "gpt-5.3-codex"
    agent._interrupt_requested = False
    agent._compute_non_stream_stale_timeout = lambda _kw: 90.0

    def _boom(a, api_kwargs, make_client=None, **_kw):
        a._claim_stream_writer()
        raise RuntimeError("empty codex stream")

    monkeypatch.setattr("agent.chat_completion_helpers._dispatch_nonstreaming_api_request", _boom)
    try:
        direct_api_call(agent, {})
    except RuntimeError:
        pass

    assert "token" not in vars(agent._stream_writer_tls)
    # Fallback worker claims on another thread; owner thread must stay non-claimer (not superseded).
    t = threading.Thread(target=agent._claim_stream_writer)
    t.start()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert agent._stream_writer_superseded() is False


def test_suppressed_tool_text_does_not_bypass_writer_fence():
    import threading
    from agent.chat_completion_helpers import _StreamingCall

    agent = _real_agent()
    seen = []
    agent.stream_delta_callback = seen.append
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call._quiet = lambda fn: fn()

    call._writer_token = agent._claim_stream_writer()
    # Another thread supersedes the writer.
    t = threading.Thread(target=agent._claim_stream_writer)
    t.start()
    t.join(timeout=2.0)
    assert not t.is_alive()

    call._route_suppressed_text("stale-tool")
    assert seen == []


def test_monitor_exception_cancels_whole_request_before_first_attempt():
    import threading
    from types import SimpleNamespace
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_single_writer import REFUSED_WRITER_TOKEN, claim_writer_for_attempt

    agent = _real_agent()
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0}
    call._request_cancelled = {"value": False}
    call._attempt_stream_response = None
    call._writer_token = None
    call.clients = SimpleNamespace(close_once=lambda _r: None)
    call._shutdown_stale_attempt_socket = lambda _r: None

    call._cancel_request("monitor_exception")
    assert call._request_cancelled["value"] is True
    assert claim_writer_for_attempt(call, 1) == REFUSED_WRITER_TOKEN


def test_cancel_during_first_delta_fences_live_text_emission():
    import threading
    from types import SimpleNamespace
    from agent.chat_completion_helpers import _StreamingCall

    agent = _real_agent()
    delivered = []
    agent.stream_delta_callback = delivered.append
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0}
    call._request_cancelled = {"value": False}
    call._attempt_stream_response = None
    call.clients = SimpleNamespace(close_once=lambda _r: None)
    call._shutdown_stale_attempt_socket = lambda _r: None
    call._writer_token = agent._claim_stream_writer()
    call.first_delta_fired = {"done": False}
    call.deltas_were_sent = {"yes": False}
    call._quiet = lambda fn: fn()
    call.on_first_delta = lambda: call._cancel_request("stop_in_first_delta")

    call._emit_text("OLD")
    assert delivered == []
    assert call.deltas_were_sent["yes"] is False


def test_cancel_during_inline_reasoning_fences_visible_remainder():
    import threading
    from types import SimpleNamespace
    from agent.chat_completion_helpers import _StreamingCall

    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    agent._reset_stream_delivery_tracking()
    agent._stream_reasoning_hooks_enabled = False
    delivered_text = []
    delivered_reasoning = []
    agent.stream_delta_callback = delivered_text.append
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0}
    call._request_cancelled = {"value": False}
    call._attempt_stream_response = None
    call.clients = SimpleNamespace(close_once=lambda _r: None)
    call._shutdown_stale_attempt_socket = lambda _r: None
    from agent.stream_single_writer import claim_writer_for_attempt
    call._writer_token = claim_writer_for_attempt(call, 1)
    call.first_delta_fired = {"done": True}
    call.deltas_were_sent = {"yes": False}
    call._quiet = lambda fn: fn()

    def _on_reasoning(text):
        delivered_reasoning.append(text)
        call._cancel_request("monitor_exception")

    agent.reasoning_callback = _on_reasoning
    call._emit_text("<think>internal</think>VISIBLE")
    assert delivered_reasoning == ["internal"]
    assert delivered_text == []


def test_retired_codex_request_cannot_overwrite_new_turn_token():
    from agent.chat_completion_nonstream import _NonStreamRequest
    from agent.stream_single_writer import capture_turn_generation, retire_stream_writer

    agent = _real_agent()
    agent.api_mode = "codex_responses"
    agent.provider = "openai-codex"
    agent.model = "gpt-5.3-codex"
    agent._compute_non_stream_stale_timeout = lambda _kw: 90.0
    old_req = _NonStreamRequest(agent, {})
    old_req._turn_generation = capture_turn_generation(agent)
    old_req._retire_codex_request_token()

    retire_stream_writer(agent)
    new_req = _NonStreamRequest(agent, {})
    new_req._turn_generation = capture_turn_generation(agent)
    new_req._install_codex_request_token()

    old_req._install_codex_request_token()
    assert agent._active_codex_stream_request_token is new_req.codex_token


def test_unretired_stale_generation_codex_request_cannot_overwrite_token():
    from agent.chat_completion_nonstream import _NonStreamRequest
    from agent.stream_single_writer import capture_turn_generation, retire_stream_writer

    agent = _real_agent()
    agent.api_mode = "codex_responses"
    agent.provider = "openai-codex"
    agent.model = "gpt-5.3-codex"
    agent._compute_non_stream_stale_timeout = lambda _kw: 90.0
    old_req = _NonStreamRequest(agent, {})
    old_req._turn_generation = capture_turn_generation(agent)

    retire_stream_writer(agent)
    new_req = _NonStreamRequest(agent, {})
    new_req._turn_generation = capture_turn_generation(agent)
    new_req._install_codex_request_token()

    old_req._install_codex_request_token()
    assert agent._active_codex_stream_request_token is new_req.codex_token


def test_cancel_during_first_display_callback_stops_second_sink_and_hook():
    from run_agent import AIAgent
    from agent.stream_single_writer import supersede_stream_writer

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._reset_stream_delivery_tracking()
    seen_primary, seen_secondary, seen_hooks = [], [], []
    token = agent._claim_stream_writer()

    def _first(text):
        seen_primary.append(text)
        supersede_stream_writer(agent, token)

    agent.stream_delta_callback = _first
    agent._stream_callback = seen_secondary.append
    agent._enqueue_stream_hook = lambda event, **kw: seen_hooks.append((event, kw))

    agent._fire_stream_delta("VISIBLE")
    assert seen_primary == ["VISIBLE"]
    assert seen_secondary == []
    assert seen_hooks == []
    assert agent._current_streamed_assistant_text == ""


def test_stale_attempt_cancel_supersedes_writer_during_inline_reasoning():
    import threading
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._reset_stream_delivery_tracking()
    agent._stream_reasoning_hooks_enabled = False
    delivered_text = []
    agent.stream_delta_callback = delivered_text.append
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0}
    call._request_cancelled = {"value": False}
    call._writer_token = agent._claim_stream_writer()
    call.stream_attempt_state["writer_tokens"] = {1: call._writer_token}
    call.first_delta_fired = {"done": True}
    call.deltas_were_sent = {"yes": False}
    call._quiet = lambda fn: fn()
    agent.reasoning_callback = lambda _t: call._cancel_current_stream_attempt("stale_kill")

    call._emit_text("<think>internal</think>VISIBLE")
    assert delivered_text == []
    assert agent._current_streamed_assistant_text == ""


def test_cancelling_attempt_one_never_supersedes_replacement_attempt_two():
    import threading
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_single_writer import claim_writer_for_attempt, stream_writer_is_current

    agent = _real_agent()
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0}
    call._request_cancelled = {"value": False}

    tok1 = claim_writer_for_attempt(call, 1)
    call._writer_token = tok1
    call._cancel_current_stream_attempt("stale_kill")
    assert not stream_writer_is_current(agent, tok1)

    with call.stream_attempt_lock:
        call.stream_attempt_state["current"] = 2
    tok2 = claim_writer_for_attempt(call, 2)
    call._writer_token = tok2
    assert stream_writer_is_current(agent, tok2)
    # Re-cancelling attempt 1's captured token must not invalidate attempt 2.
    from agent.stream_single_writer import supersede_stream_writer
    supersede_stream_writer(agent, tok1)
    assert stream_writer_is_current(agent, tok2)


def test_replacement_claim_clears_prior_cancelled_attempt_tracked_text():
    from run_agent import AIAgent
    from agent.stream_single_writer import supersede_stream_writer

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._reset_stream_delivery_tracking()
    seen = []
    agent.stream_delta_callback = seen.append
    tok1 = agent._claim_stream_writer()
    agent._fire_stream_delta("old preamble")
    assert agent._current_streamed_assistant_text == "old preamble"

    # Supersede attempt 1 before it can reset, then admit replacement attempt 2.
    supersede_stream_writer(agent, tok1)
    agent._reset_stream_delivery_tracking()  # fenced no-op for superseded worker
    agent._claim_stream_writer()
    agent._fire_stream_delta("new preamble")
    assert agent._current_streamed_assistant_text == "new preamble"


def test_cancel_during_reasoning_callback_fences_reasoning_plugin_hook():
    from run_agent import AIAgent
    from agent.stream_single_writer import supersede_stream_writer

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._reset_stream_delivery_tracking()
    agent._stream_reasoning_hooks_enabled = True
    seen_hooks = []
    token = agent._claim_stream_writer()
    agent.reasoning_callback = lambda _t: supersede_stream_writer(agent, token)
    agent._enqueue_stream_hook = lambda event, **kw: seen_hooks.append((event, kw))

    agent._fire_reasoning_delta("secret thought")
    assert seen_hooks == []


def test_watchdog_kill_skips_when_attempt_has_already_advanced():
    import threading
    from types import SimpleNamespace
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_single_writer import claim_writer_for_attempt, stream_writer_is_current

    agent = _real_agent()
    closed = []
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.api_kwargs = {"model": "test/model", "messages": []}
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._stream_stale_timeout = 30.0
    call._attempt_stream_response = None
    call._stale_counted_attempts = set()
    call.clients = SimpleNamespace(close_once=closed.append)
    call._shutdown_stale_attempt_socket = lambda _r: None
    call._count_stale_attempt = lambda: None
    call._rearm_or_abandon_after_kill = lambda _e: None

    tok1 = claim_writer_for_attempt(call, 1)
    call._writer_token = tok1
    diagnostics = []
    agent._buffer_diagnostic_status = diagnostics.append

    # Attempt advances to 2 before the stale kill for attempt 1 commits.
    with call.stream_attempt_lock:
        call.stream_attempt_state["current"] = 2
    call._writer_token = claim_writer_for_attempt(call, 2)

    call._kill_stale_stream(31.0, attempt=1)
    assert diagnostics == []
    assert closed == []
    assert 2 not in call.stream_attempt_state["cancelled"]
    assert stream_writer_is_current(agent, call._writer_token)


def test_cancel_during_uncached_reasoning_config_lookup_skips_hook(monkeypatch):
    from run_agent import AIAgent
    from agent.stream_single_writer import supersede_stream_writer
    import agent.plugin_stream_hooks as psh

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._reset_stream_delivery_tracking()
    agent._stream_reasoning_hooks_enabled = None
    seen_hooks = []
    token = agent._claim_stream_writer()

    def _slow_lookup():
        supersede_stream_writer(agent, token)
        return True

    monkeypatch.setattr(psh, "stream_reasoning_deltas_enabled", _slow_lookup)
    agent._enqueue_stream_hook = lambda event, **kw: seen_hooks.append((event, kw))

    agent._fire_reasoning_delta("late thought")
    assert seen_hooks == []
    assert agent._stream_reasoning_hooks_enabled is None


def test_watchdog_close_and_accounting_never_cross_into_replacement_attempt():
    import threading
    from types import SimpleNamespace
    from agent.chat_completion_helpers import _RequestClientRegistry, _StreamingCall
    from agent.stream_single_writer import claim_writer_for_attempt

    agent = _real_agent()
    aborted = []
    agent._abort_request_openai_client = lambda client, reason="": aborted.append((client, reason))
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.api_kwargs = {"model": "test/model", "messages": []}
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._stream_stale_timeout = 30.0
    call._attempt_stream_response = None
    call._stale_counted_attempts = set()
    call._last_killed_attempt = 0
    call._same_attempt_kills = 0
    call._released_attempt = 0
    call._liveness_withheld_at = None
    call.worker = None
    call.last_chunk_time = {"t": 0.0}
    call._lifetime = SimpleNamespace(started=0.0)
    call.clients = _RequestClientRegistry(agent)
    call.clients.set_client("client_A", attempt_id=1)
    call._shutdown_stale_attempt_socket = lambda _r: None
    call._writer_token = claim_writer_for_attempt(call, 1)

    # Worker advances to attempt 2 and registers client_B during diagnostic publication AFTER cancel.
    def _advance_after_cancel(_msg):
        with call.stream_attempt_lock:
            call.stream_attempt_state["current"] = 2
        call.clients.set_client("client_B", attempt_id=2)

    agent._buffer_diagnostic_status = _advance_after_cancel
    call._kill_stale_stream(31.0, attempt=1)
    assert aborted == []
    assert call.clients.client == "client_B"
    assert call._stale_counted_attempts == {1}
    assert call._last_killed_attempt == 1


def test_reasoning_and_tool_callbacks_fenced_when_retired_during_note_first_output(monkeypatch):
    import agent.stream_delivery as sd
    from run_agent import AIAgent
    from agent.stream_single_writer import retire_stream_writer

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._reset_stream_delivery_tracking()
    old_seen, new_seen = [], []
    agent.reasoning_callback = old_seen.append
    agent.tool_gen_callback = old_seen.append
    agent._claim_stream_writer()

    def _retire_on_note(a, _kind):
        import threading
        t = threading.Thread(target=retire_stream_writer, args=(a,))
        t.start()
        t.join(timeout=2.0)
        a.reasoning_callback = new_seen.append
        a.tool_gen_callback = new_seen.append

    monkeypatch.setattr(sd, "note_first_output", _retire_on_note)
    agent._fire_reasoning_delta("old reasoning")
    agent._claim_stream_writer()
    agent.tool_gen_callback = old_seen.append
    agent._fire_tool_gen_started("old tool")
    assert old_seen == []
    assert new_seen == []


def test_moa_stream_handle_inherits_attempt_id_for_watchdog_close():
    from types import SimpleNamespace
    from agent.chat_completion_helpers import _RequestClientRegistry

    closed = []
    reg = _RequestClientRegistry(_real_agent())
    reg.set_client(SimpleNamespace(), attempt_id=3)
    reg.set_stream_handle(SimpleNamespace(close=lambda: closed.append("moa")))
    reg.close_once("stale_stream_kill", expected_attempt=2)
    assert closed == []
    reg.close_once("stale_stream_kill", expected_attempt=3)
    assert closed == ["moa"]


def test_abandon_wedged_worker_skips_when_replacement_attempt_is_active():
    import threading
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_single_writer import claim_writer_for_attempt, stream_writer_is_current

    agent = _real_agent()
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.api_kwargs = {"model": "test/model"}
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._released_attempt = 0
    call._same_attempt_kills = 3
    call._call_done = threading.Event()
    call._abandon_error = None
    tok1 = claim_writer_for_attempt(call, 1)
    with call.stream_attempt_lock:
        call.stream_attempt_state["current"] = 2
    tok2 = claim_writer_for_attempt(call, 2)

    assert call._abandon_wedged_worker(31.0, 1, "stale") is False
    assert call._request_cancelled["value"] is False
    assert not call._call_done.is_set()
    assert stream_writer_is_current(agent, tok2)
    assert not stream_writer_is_current(agent, tok1)


def test_visible_delivery_before_stale_cancel_prevents_invisible_delta_retry():
    import threading
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_single_writer import claim_writer_for_attempt

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._reset_stream_delivery_tracking()
    seen = []
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._writer_token = claim_writer_for_attempt(call, 1)
    call.first_delta_fired = {"done": True}
    call.deltas_were_sent = {"yes": False}
    call.result = {"partial_tool_names": []}
    call.provider_tool_in_flight = {"yes": False}
    call.prompt_progress = {"progress": None}
    call._quiet = lambda fn: fn()

    def _primary(text):
        seen.append(text)
        call._cancel_current_stream_attempt("stale_stream_kill", expected_attempt=1)

    agent.stream_delta_callback = _primary
    call._emit_text("Visible answer")
    assert seen == ["Visible answer"]
    assert call._visible_text_delivered() is True
    assert call._forget_invisible_deltas(TimeoutError("stale")) is False
    assert call.deltas_were_sent["yes"] is True
    stub = call._partial_stream_stub(TimeoutError("stale"))
    assert stub.choices[0].message.content == "Visible answer"

    # Attempt 2 starts clean; whitespace-only deltas remain invisible so retry is allowed.
    call._start_stream_attempt()
    call._writer_token = claim_writer_for_attempt(call, 2)
    agent.stream_delta_callback = lambda _t: None
    call._emit_text("   \n")
    assert call._visible_text_delivered() is False


def test_continuation_stub_uses_attempt_local_delivered_text_over_partial_or_foreign_shared_buffer():
    import threading
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_single_writer import claim_stream_writer, claim_writer_for_attempt

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._reset_stream_delivery_tracking()
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._delivered_text_parts = []
    call._writer_token = claim_writer_for_attempt(call, 1)
    call.first_delta_fired = {"done": True}
    call.deltas_were_sent = {"yes": False}
    call.result = {"partial_tool_names": []}
    call.provider_tool_in_flight = {"yes": False}
    call.prompt_progress = {"progress": None}
    call._quiet = lambda fn, *a: fn(*a)

    seen = []

    def _primary(text):
        seen.append(text)
        if text == "world":
            call._cancel_current_stream_attempt("stale_stream_kill", expected_attempt=1)

    agent.stream_delta_callback = _primary
    call._emit_text("Hello ")
    call._emit_text("world")
    assert seen == ["Hello ", "world"]
    assert agent._current_streamed_assistant_text == "Hello "
    assert call._partial_stream_stub(TimeoutError("stale")).choices[0].message.content == "Hello world"

    # Replacement writer claims sink and writes "NEW"; old attempt stub still preserves its own text
    # and never mutates the replacement writer's shared buffer.
    replacement = claim_stream_writer(agent)
    agent.stream_delta_callback = lambda _t: None
    agent._fire_stream_delta("NEW")
    assert agent._current_streamed_assistant_text == "NEW"
    assert call._partial_stream_stub(TimeoutError("stale")).choices[0].message.content == "Hello world"
    assert agent._current_streamed_assistant_text == "NEW"

    # Invisible old attempt does not adopt foreign replacement text.
    empty_call = _StreamingCall.__new__(_StreamingCall)
    empty_call.agent = agent
    empty_call._delivered_text_parts = []
    empty_call.result = {"partial_tool_names": []}
    assert empty_call._visible_text_delivered() is False
    assert empty_call._partial_stream_stub(TimeoutError("stale")).choices[0].message.content is None
    assert replacement is not None


def test_mid_tool_reconnect_marker_emits_from_replacement_attempt_after_stale_kill():
    import threading
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._reset_stream_delivery_tracking()
    seen = []
    agent.stream_delta_callback = seen.append
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._delivered_text_parts = []
    call._pending_reconnect_marker = None
    call.result = {"partial_tool_names": []}
    call.provider_tool_in_flight = {"yes": False}
    call.prompt_progress = {"progress": None}
    call._quiet = lambda fn, *a: fn(*a)

    call._claim_attempt_writer(1)
    call._cancel_current_stream_attempt("stale_stream_kill", expected_attempt=1)
    call._pending_reconnect_marker = "\n\n⚠ Connection dropped mid tool-call; reconnecting…\n\n"
    call._start_stream_attempt()
    call._claim_attempt_writer(2)
    assert any(s.startswith("\n\n⚠ ") and "reconnecting" in s for s in seen)
    assert agent._current_streamed_assistant_text == ""


def test_superseded_codex_commentary_blocked_after_transform_and_never_poisons_dedup(monkeypatch):
    from run_agent import AIAgent
    from agent.stream_single_writer import claim_stream_writer, supersede_stream_writer

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    old_seen, new_seen = [], []
    agent.interim_assistant_callback = lambda txt, **kw: old_seen.append(txt)
    tok1 = claim_stream_writer(agent)
    orig_visible = agent._visible_commentary

    def _supersede_during_transform(txt):
        res = orig_visible(txt)
        supersede_stream_writer(agent, tok1)
        agent.interim_assistant_callback = lambda t, **kw: new_seen.append(t)
        agent._delivered_interim_texts = set()
        return res

    monkeypatch.setattr(agent, "_visible_commentary", _supersede_during_transform)
    agent._fire_streamed_codex_commentary("old turn")
    assert old_seen == []
    assert new_seen == []
    assert getattr(agent, "_delivered_interim_texts", set()) == set()


def test_suppressed_tool_text_and_replay_reconnect_marker():
    import threading
    from types import SimpleNamespace
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._reset_stream_delivery_tracking()
    seen = []
    agent.stream_delta_callback = seen.append
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._delivered_text_parts = []
    call._pending_reconnect_marker = None
    call.first_delta_fired = {"done": True}
    call.on_first_delta = None
    call.deltas_were_sent = {"yes": False}
    call.result = {"partial_tool_names": ["read_file"]}
    call.provider_tool_in_flight = {"yes": False}
    call.prompt_progress = {"progress": None}
    call._quiet = lambda fn, *a: fn(*a)

    call._claim_attempt_writer(1)
    call._route_suppressed_text("B")
    assert call.deltas_were_sent["yes"] is True
    assert call._partial_stream_stub(TimeoutError("drop")).choices[0].message.content.startswith("B")

    # Ordinary transport retry discards buffered partial tags instead of flushing them to the UI.
    seen.clear()
    call._start_stream_attempt()
    call._claim_attempt_writer(2)
    call._emit_text("<thi")
    assert seen == []
    assert call._forget_invisible_deltas(ConnectionError("drop")) is False
    assert seen == []
    assert call.deltas_were_sent["yes"] is False

    # Completed-response replacement drains queued reconnect marker once before replaying content.
    seen.clear()
    call._cancel_current_stream_attempt("stale_stream_kill", expected_attempt=2)
    call._pending_reconnect_marker = "\n\n⚠ Connection dropped mid tool-call; reconnecting…\n\n"
    call._start_stream_attempt()
    resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Final reply", reasoning_content=None))])
    call._replay_final_response(resp, stream_attempt_id=3)
    markers = [s for s in seen if "reconnecting" in s]
    assert len(markers) == 1 and markers[0].startswith("\n\n⚠ ")
    assert seen[-1] == "Final reply"


def test_non_claiming_owner_reset_after_supersede_discards_partial_tag_and_preserves_scrubbing():
    import threading
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    seen = []
    agent.stream_delta_callback = seen.append
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._delivered_text_parts = []
    call._pending_reconnect_marker = None
    call.result = {"partial_tool_names": []}
    call.provider_tool_in_flight = {"yes": False}
    call.prompt_progress = {"progress": None}
    call._quiet = lambda fn, *a: fn(*a)

    # Worker thread claims attempt 1 and buffers a partial '<' tag; main thread never claims.
    call._start_stream_attempt()
    worker_done = threading.Event()

    def _worker_partial_tag():
        call._claim_attempt_writer(1)
        agent._fire_stream_delta("<")
        worker_done.set()

    t = threading.Thread(target=_worker_partial_tag)
    t.start()
    assert worker_done.wait(5.0)
    t.join(5.0)

    call._cancel_current_stream_attempt("stale_stream_kill", expected_attempt=1)
    assert agent._stream_writer_superseded() is False  # genuine non-claiming owner
    agent._reset_stream_delivery_tracking()
    assert seen == []

    def _run_in_worker(fn):
        done = threading.Event()
        err = []

        def _target():
            try:
                fn()
            except BaseException as exc:
                err.append(exc)
            finally:
                done.set()

        th = threading.Thread(target=_target)
        th.start()
        assert done.wait(5.0)
        th.join(5.0)
        assert not err, err[0]

    # Replacement attempt on a fresh worker claim still scrubs split <think> tags end-to-end.
    call._start_stream_attempt()
    _run_in_worker(
        lambda: (
            call._claim_attempt_writer(2),
            [agent._fire_stream_delta(c) for c in ("<thi", "nk>secret</th", "ink>visible")],
        )
    )
    assert "".join(seen) == "visible"

    call.first_delta_fired = {"done": True}
    call.on_first_delta = None
    call.deltas_were_sent = {"yes": False}

    # Case 1: text-only visible prefix + buffered partial tag -> non-claiming owner reset emits nothing.
    seen.clear()
    call.result["partial_tool_names"] = []
    call._start_stream_attempt()
    _run_in_worker(lambda: (call._claim_attempt_writer(3), call._emit_text("answer\n<thi")))
    assert seen == ["answer\n"]
    assert agent._stream_writer_superseded() is False
    stub = call._partial_stream_stub(ConnectionError("drop"))
    assert stub.choices[0].message.content == "answer"
    agent._reset_stream_delivery_tracking()
    assert seen == ["answer\n"]

    # Case 2: buffered partial tag + incomplete tool call -> warning delivered without leaking "<thi".
    seen.clear()
    call._start_stream_attempt()
    call.result["partial_tool_names"] = ["read_file"]
    _run_in_worker(lambda: (call._claim_attempt_writer(4), call._emit_text("answer\n<thi")))
    stub = call._partial_stream_stub(ConnectionError("drop"))
    assert "Stream stalled mid tool-call (read_file)" in stub.choices[0].message.content
    assert seen[0] == "answer\n"
    assert len(seen) == 2 and seen[1].startswith("\n\n⚠ Stream stalled mid tool-call (read_file)")
    assert "<thi" not in "".join(seen)
    agent._reset_stream_delivery_tracking()
    assert "<thi" not in "".join(seen)

    # Case 3: open <think> block + incomplete tool call -> warning delivered (not swallowed by think scrubber).
    seen.clear()
    call._start_stream_attempt()
    call.result["partial_tool_names"] = ["read_file"]
    _run_in_worker(lambda: (call._claim_attempt_writer(5), call._emit_text("answer\n<think>hidden")))
    stub = call._partial_stream_stub(ConnectionError("drop"))
    assert len(seen) == 2 and "Stream stalled mid tool-call (read_file)" in seen[1]

    # Case 4: replacement writer claims and buffers "NEW\n<thi" before old partial-tool stub runs ->
    # old stub does NOT mutate replacement scrubbers/tracking, and replacement completes split <think> cleanly.
    seen.clear()
    call._start_stream_attempt()
    call.result["partial_tool_names"] = ["read_file"]
    _run_in_worker(lambda: (call._claim_attempt_writer(6), call._emit_text("answer\n")))
    old_token = call._writer_token
    rep_done = threading.Event()
    rep_continue = threading.Event()
    rep_finished = threading.Event()

    def _replacement_worker():
        agent._claim_stream_writer()
        agent._fire_stream_delta("NEW\n<thi")
        rep_done.set()
        assert rep_continue.wait(5.0)
        agent._fire_stream_delta("nk>secret</think>tail")
        rep_finished.set()

    rep_t = threading.Thread(target=_replacement_worker)
    rep_t.start()
    assert rep_done.wait(5.0)
    call._writer_token = old_token
    old_stub = call._partial_stream_stub(ConnectionError("drop"))
    assert "Stream stalled mid tool-call (read_file)" in old_stub.choices[0].message.content
    assert seen == ["answer\n", "NEW\n"]
    assert agent._current_streamed_assistant_text == "NEW\n"
    rep_continue.set()
    assert rep_finished.wait(5.0)
    rep_t.join(5.0)
    assert seen == ["answer\n", "NEW\n", "tail"]
    assert agent._current_streamed_assistant_text == "NEW\ntail"

    # Case 5: provider-controlled tool names (tags, non-strings, empty, over-long) are sanitized
    # before display, TTS, stub metadata, AND recorded assistant text; valid names pass through.
    tts_seen = []
    agent._stream_callback = tts_seen.append
    try:
        for idx, (raw_name, expected_name) in enumerate(
            (
                ("read_file\n<think>hidden</think>", "tool"),
                ("<memory-context>\nhidden\n</memory-context>", "tool"),
                ("read_file\n<memory-context>\nhidden\n</memory-context>", "tool"),
                (["bad"], "tool"),
                (123, "tool"),
                ("", "tool"),
                ("a" * 81, "tool"),
                ("mcp:server/tool-1.2", "mcp:server/tool-1.2"),
            ),
            start=7,
        ):
            seen.clear()
            tts_seen.clear()
            call._start_stream_attempt()
            call.result["partial_tool_names"] = [raw_name]
            _run_in_worker(lambda a=idx: (call._claim_attempt_writer(a), call._emit_text("answer\n<thi")))
            stub = call._partial_stream_stub(ConnectionError("drop"))
            assert f"({expected_name})" in stub.choices[0].message.content
            assert stub._dropped_tool_names == [expected_name]
            for channel in (seen, tts_seen):
                assert len(channel) == 2
                assert f"({expected_name})" in channel[1]
                assert "hidden" not in channel[1] and "<think>" not in channel[1]
                assert "<memory-context>" not in channel[1] and "<thi" not in channel[1]
            recorded = agent._current_streamed_assistant_text
            assert f"({expected_name})" in recorded
            assert "hidden" not in recorded and "<memory-context>" not in recorded and "<thi" not in recorded
    finally:
        agent._stream_callback = None

    # Case 5b: suppressed tool-turn text respects an open <think> block AND rechecks admission after scrubbing.
    seen.clear()
    call._start_stream_attempt()
    call.result["partial_tool_names"] = ["read_file"]
    _run_in_worker(
        lambda: (
            call._claim_attempt_writer(15),
            call._emit_text("answer\n<think>hidden"),
            call._route_suppressed_text("private suffix"),
        )
    )
    stub = call._partial_stream_stub(ConnectionError("drop"))
    assert "private suffix" not in "".join(seen)
    assert "private suffix" not in stub.choices[0].message.content

    # Cancellation during suppressed-text scrubbing blocks callback and continuation accounting.
    seen.clear()
    call._start_stream_attempt()
    orig_scrub = agent._scrub_active_stream_delta

    def _cancel_during_scrub(text):
        call._cancel_current_stream_attempt("stale_stream_kill", expected_attempt=16)
        return orig_scrub(text)

    agent._scrub_active_stream_delta = _cancel_during_scrub
    try:
        _run_in_worker(lambda: (call._claim_attempt_writer(16), call._route_suppressed_text("old")))
    finally:
        agent._scrub_active_stream_delta = orig_scrub
    assert seen == []
    assert call._delivered_visible_text() == ""

    # Case 6: watchdog stale-stream kill supersedes writer token, yet partial-tool stub STILL delivers
    # live warning when no replacement writer has claimed — and refuses it once a replacement claims.
    seen.clear()
    call._start_stream_attempt()
    call.result["partial_tool_names"] = ["read_file"]
    _run_in_worker(lambda: (call._claim_attempt_writer(17), call._emit_text("answer\n<thi")))
    assert call._cancel_current_stream_attempt("stale_stream_kill", expected_attempt=17) is True
    stub = call._partial_stream_stub(TimeoutError("stale"))
    assert len(seen) == 2 and "Stream stalled mid tool-call (read_file)" in seen[1] and "<thi" not in "".join(seen)
    assert "Stream stalled mid tool-call (read_file)" in stub.choices[0].message.content

    seen.clear()
    call._start_stream_attempt()
    call.result["partial_tool_names"] = ["read_file"]
    _run_in_worker(lambda: (call._claim_attempt_writer(18), call._emit_text("answer\n")))
    assert call._cancel_current_stream_attempt("stale_stream_kill", expected_attempt=18) is True
    _run_in_worker(lambda: (agent._claim_stream_writer(), agent._fire_stream_delta("NEW\n")))
    stub = call._partial_stream_stub(TimeoutError("stale"))
    assert seen == ["answer\n", "NEW\n"]
    assert "Stream stalled mid tool-call (read_file)" in stub.choices[0].message.content

    # Positive control: genuinely completed response ending in literal "<" still flushes normally.
    seen.clear()
    call.result["partial_tool_names"] = []
    call._start_stream_attempt()
    _run_in_worker(lambda: (call._claim_attempt_writer(19), call._emit_text("a <")))
    agent._reset_stream_delivery_tracking()
    assert "".join(seen) == "a <"


def test_legacy_emitter_compatibility_and_o1_cursor():
    """Fence-less legacy agents fail closed, replacement writers never contaminate legacy slices,
    same-owner property-setter legacy overrides preserve text, and modern _emit_text is O(1)."""
    import threading
    from types import SimpleNamespace
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall

    def _run_in_worker(fn):
        err = []
        done = threading.Event()

        def _t():
            try:
                fn()
            except BaseException as exc:
                err.append(exc)
            finally:
                done.set()

        threading.Thread(target=_t, daemon=True).start()
        assert done.wait(timeout=5)
        if err:
            raise err[0]

    # 1. Fence-less legacy/duck-typed agent lacking _stream_writer_superseded, _deliver_owned_warning_delta,
    # and _scrub_active_stream_delta: suppressed text fails closed without AttributeError, and legacy
    # None-returning _fire_stream_delta captures prefix into attempt-local parts surviving cancel.
    legacy_seen = []
    legacy = SimpleNamespace(
        provider="openai",
        model="test/model",
        stream_delta_callback=legacy_seen.append,
        _warning_presentation_enabled=lambda: True,
        _current_streamed_assistant_text="",
        _record_streamed_assistant_text=lambda _t: None,
        _reset_stream_delivery_tracking=lambda **_kw: None,
    )

    def _legacy_fire(t):
        legacy._current_streamed_assistant_text += t
        legacy_seen.append(t)

    legacy._fire_stream_delta = _legacy_fire
    lcall = _StreamingCall.__new__(_StreamingCall)
    lcall.agent = legacy
    lcall.stream_attempt_lock = threading.Lock()
    lcall.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    lcall._request_cancelled = {"value": False}
    lcall._delivered_text_parts = []
    lcall._pending_reconnect_marker = None
    lcall.result = {"partial_tool_names": []}
    lcall.provider_tool_in_flight = {"yes": False}
    lcall.prompt_progress = {"progress": None}
    lcall.first_delta_fired = {"done": True}
    lcall.on_first_delta = None
    lcall.deltas_were_sent = {"yes": False}
    lcall._quiet = lambda fn, *a: fn(*a)
    lcall._start_stream_attempt()
    lcall._emit_text("prefix")
    lcall._route_suppressed_text("raw<think>secret</think>")
    assert legacy_seen == ["prefix"]
    legacy._scrub_active_stream_delta = lambda t: t
    lcall._route_suppressed_text("suffix")
    lcall._cancel_current_stream_attempt("stale_stream_kill", expected_attempt=1)
    assert lcall._delivered_visible_text() == "prefixsuffix"
    lcall.result["partial_tool_names"] = ["read_file"]
    lstub = lcall._partial_stream_stub(ConnectionError("drop"))
    assert "prefixsuffix" in lstub.choices[0].message.content
    assert "Stream stalled mid tool-call (read_file)" in lstub.choices[0].message.content

    # 2. Modern StreamDeliveryMixin agent: replacement writer claiming inside legacy emitter,
    # O(1) cursor (0 joined-property reads with setter intact), and same-owner += setter override.
    seen = []
    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.stream_delta_callback = seen.append
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._delivered_text_parts = []
    call._pending_reconnect_marker = None
    call.result = {"partial_tool_names": []}
    call.provider_tool_in_flight = {"yes": False}
    call.prompt_progress = {"progress": None}
    call.first_delta_fired = {"done": True}
    call.on_first_delta = None
    call.deltas_were_sent = {"yes": False}
    call._quiet = lambda fn, *a: fn(*a)

    orig_fire = agent._fire_stream_delta

    def _legacy_fire_with_replacement(text):
        orig_fire(text)
        _run_in_worker(lambda: (agent._claim_stream_writer(), orig_fire("replacement answer")))

    call._start_stream_attempt()
    agent._fire_stream_delta = _legacy_fire_with_replacement
    try:
        _run_in_worker(lambda: (call._claim_attempt_writer(1), call._emit_text("old answer")))
    finally:
        agent._fire_stream_delta = orig_fire
    assert seen == ["old answer", "replacement answer"]
    assert call._delivered_visible_text() == "old answer"
    call.result["partial_tool_names"] = ["read_file"]
    stub_no_leak = call._partial_stream_stub(ConnectionError("drop"))
    assert "old answer" in stub_no_leak.choices[0].message.content
    assert "replacement answer" not in stub_no_leak.choices[0].message.content

    seen.clear()
    join_reads = [0]
    orig_prop = type(agent)._current_streamed_assistant_text

    def _counting_prop(self_a):
        join_reads[0] += 1
        return orig_prop.fget(self_a)

    type(agent)._current_streamed_assistant_text = orig_prop.getter(_counting_prop)
    try:
        call._start_stream_attempt()
        _run_in_worker(lambda: (call._claim_attempt_writer(2), [call._emit_text(f"t{i} ") for i in range(25)]))
    finally:
        type(agent)._current_streamed_assistant_text = orig_prop
    assert isinstance(call._writer_token, int) and call._writer_token > 0
    assert len(seen) == 25
    assert join_reads[0] == 0

    seen.clear()
    call._start_stream_attempt()

    def _legacy_setter_fire(text):
        agent._current_streamed_assistant_text += text
        seen.append(text)
        if text == "second":
            call._cancel_current_stream_attempt("stale_stream_kill", expected_attempt=3)

    agent._fire_stream_delta = _legacy_setter_fire
    try:
        _run_in_worker(lambda: (call._claim_attempt_writer(3), call._emit_text("first "), call._emit_text("second")))
    finally:
        agent._fire_stream_delta = orig_fire
    assert seen == ["first ", "second"]
    assert call._delivered_visible_text() == "first second"
    assert call._forget_invisible_deltas(TimeoutError("stale")) is False
    assert call.deltas_were_sent["yes"] is True

    # 2b. Reentrant writer claim on the SAME thread inside display callback must still fence out
    # secondary callback, plugin hook, and replacement accumulator ('NEW', never 'NEWOLD').
    primary_seen, secondary_seen, hook_seen = [], [], []
    agent2 = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    orig_hook = agent2._enqueue_stream_hook
    agent2._enqueue_stream_hook = lambda ev, **kw: hook_seen.append((ev, kw.get("delta")))

    def _reentrant_primary(text):
        primary_seen.append(text)
        if text == "OLD":
            agent2._claim_stream_writer()
            agent2._fire_stream_delta("NEW")

    agent2.stream_delta_callback = _reentrant_primary
    agent2._stream_callback = secondary_seen.append
    try:
        agent2._claim_stream_writer()
        agent2._fire_stream_delta("OLD")
    finally:
        agent2._enqueue_stream_hook = orig_hook
    assert primary_seen == ["OLD", "NEW"]
    assert secondary_seen == ["NEW"]
    assert hook_seen == [("on_stream_delta", "NEW")]
    assert agent2._current_streamed_assistant_text == "NEW"

    # 3. String-only fenced legacy agent where replacement writer claims DURING the shared-text getter:
    class _RacingStrLegacyAgent:
        provider = "openai"
        model = "test/model"
        stream_delta_callback = None

        def __init__(self):
            self.token = 1
            self.text = ""
            self.in_post_read = False

        def _stream_writer_is_current(self, tok):
            return tok == self.token

        @property
        def _current_streamed_assistant_text(self):
            if self.in_post_read:
                self.token = 2
                self.text = "NEW ANSWER"
            return self.text

        def _fire_stream_delta(self, _t):
            self.in_post_read = True

    r_agent = _RacingStrLegacyAgent()
    rcall = _StreamingCall.__new__(_StreamingCall)
    rcall.agent = r_agent
    rcall.stream_attempt_lock = threading.Lock()
    rcall.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    rcall._request_cancelled = {"value": False}
    rcall._delivered_text_parts = []
    rcall._pending_reconnect_marker = None
    rcall.result = {"partial_tool_names": []}
    rcall.provider_tool_in_flight = {"yes": False}
    rcall.prompt_progress = {"progress": None}
    rcall.first_delta_fired = {"done": True}
    rcall.on_first_delta = None
    rcall.deltas_were_sent = {"yes": False}
    rcall._quiet = lambda fn, *a: fn(*a)
    rcall._start_stream_attempt()
    rcall._writer_token = 1
    rcall._emit_text("old")
    assert rcall._delivered_visible_text() == ""


def test_reentrant_replacement_fences_marker_suppressed_hold_and_flush():
    """Same-thread reentrant _claim_stream_writer() inside callbacks must not leak hidden reasoning
    or contaminate replacement accumulators across reconnect marker, suppressed text, handoff hold, and tail flush."""
    import threading
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall
    from agent.stream_delivery import settle_handoff_hold

    def _new_agent():
        return AIAgent(
            api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
            quiet_mode=True, skip_context_files=True, skip_memory=True,
        )

    def _new_call(a):
        c = _StreamingCall.__new__(_StreamingCall)
        c.agent = a
        c.stream_attempt_lock = threading.Lock()
        c.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
        c._request_cancelled = {"value": False}
        c._delivered_text_parts = []
        c._pending_reconnect_marker = None
        c.result = {"partial_tool_names": []}
        c.provider_tool_in_flight = {"yes": False}
        c.prompt_progress = {"progress": None}
        c.first_delta_fired = {"done": True}
        c.on_first_delta = None
        c.deltas_were_sent = {"yes": False}
        c._quiet = lambda fn, *args: fn(*args)
        return c

    # 1. Reconnect marker callback claims replacement emitting split '<thi' + 'nk>hidden</think>END':
    a1, seen1 = _new_agent(), []
    c1 = _new_call(a1)
    c1._start_stream_attempt()
    c1._pending_reconnect_marker = "\n\nmarker"

    def _marker_cb(t):
        seen1.append(t)
        if "marker" in t:
            a1._claim_stream_writer()
            a1._fire_stream_delta("<thi")

    a1.stream_delta_callback = _marker_cb
    c1._claim_attempt_writer(1)
    a1._fire_stream_delta("nk>hidden</think>END")
    assert "hidden" not in "".join(seen1) and "<thi" not in "".join(seen1)
    assert a1._current_streamed_assistant_text == "END"

    # 2. Suppressed tool-turn text callback claims replacement emitting 'NEW':
    a2, seen2 = _new_agent(), []
    c2 = _new_call(a2)
    c2._start_stream_attempt()

    def _suppressed_cb(t):
        seen2.append(t)
        if t == "OLD":
            a2._claim_stream_writer()
            a2._fire_stream_delta("NEW")

    a2.stream_delta_callback = _suppressed_cb
    c2._claim_attempt_writer(1)
    c2._route_suppressed_text("OLD")
    assert seen2 == ["OLD", "NEW"]
    assert a2._current_streamed_assistant_text == "NEW"
    assert c2._delivered_visible_text() == "OLD"

    # 3. Handoff hold settlement callback claims replacement emitting 'NEW':
    a3, hooks3 = _new_agent(), []
    a3._enqueue_stream_hook = lambda ev, **kw: hooks3.append(kw.get("delta"))
    a3._claim_stream_writer()
    a3._stream_handoff_hold.feed("[")

    def _hold_cb(t):
        if t == "[":
            a3._claim_stream_writer()
            a3._fire_stream_delta("NEW")

    a3.stream_delta_callback = _hold_cb
    settle_handoff_hold(a3, deliver=True)
    assert a3._current_streamed_assistant_text == "NEW"
    assert hooks3 == ["NEW"]

    # 4. Scrubber-tail flush callback claims replacement emitting 'NEW':
    a4 = _new_agent()
    a4._claim_stream_writer()
    a4._fire_stream_delta("<")

    def _flush_cb(t):
        if t == "<":
            a4._claim_stream_writer()
            a4._fire_stream_delta("NEW")

    a4.stream_delta_callback = _flush_cb
    a4._reset_stream_delivery_tracking()
    assert a4._current_streamed_assistant_text == "NEW"

    # 5. Mid-tool transient retry cleanup must not reset replacement writer's split-tag scrubber:
    import httpx
    a5, seen5 = _new_agent(), []
    c5 = _new_call(a5)
    c5.api_kwargs, c5._last_retry_error = {"model": "test/model"}, None
    c5._retry_after_drop = lambda *a, **kw: None
    c5._start_stream_attempt()
    c5.provider_tool_in_flight["yes"] = True
    c5._claim_attempt_writer(1)

    def _mid_tool_cb(t):
        seen5.append(t)
        if t == "OLD":
            a5._claim_stream_writer()
            a5._fire_stream_delta("NEW<thi")

    a5.stream_delta_callback = _mid_tool_cb
    c5._emit_text("OLD")
    assert c5._handle_stream_error(httpx.ReadError("drop"), attempt=0, max_retries=2, stream_attempt_id=1) is True
    a5._fire_stream_delta("nk>hidden</think>END")
    assert seen5 == ["OLD", "NEW", "END"]
    assert a5._current_streamed_assistant_text == "NEWEND"

    # 6. Invisible-delta retry cleanup must not reset replacement writer's split-tag scrubber:
    a6, seen6 = _new_agent(), []
    c6 = _new_call(a6)
    c6._start_stream_attempt()
    c6._claim_attempt_writer(1)
    c6.deltas_were_sent["yes"] = True
    c6.first_delta_fired["done"] = True
    a6._claim_stream_writer()
    a6.stream_delta_callback = seen6.append
    a6._fire_stream_delta("NEW<thi")
    assert c6._forget_invisible_deltas(httpx.ReadError("drop")) is False
    assert c6.deltas_were_sent["yes"] is False
    a6._fire_stream_delta("nk>hidden</think>END")
    assert seen6 == ["NEW", "END"]
    assert a6._current_streamed_assistant_text == "NEWEND"

    # 7. Non-claiming ordinary text delivery after _retire_stream_writer() must not contaminate replacement:
    a7, seen7, hooks7 = _new_agent(), [], []
    a7._retire_stream_writer()
    a7._enqueue_stream_hook = lambda ev, **kw: hooks7.append(kw.get("delta"))

    def _non_claiming_cb(t):
        seen7.append(t)
        if t == "OLD":
            a7._claim_stream_writer()
            a7._fire_stream_delta("NEW")

    a7.stream_delta_callback = _non_claiming_cb
    a7._fire_stream_delta("OLD")
    a7._fire_stream_delta("END")
    assert seen7 == ["OLD", "NEW", "END"]
    assert hooks7 == ["NEW", "END"]
    assert a7._current_streamed_assistant_text == "NEWEND"

    # 8. Stale two-thread settle_handoff_hold must not destructively release live writer's hold:
    a8 = _new_agent()
    a8._claim_stream_writer()
    b_done = threading.Event()
    def _writer_b():
        a8._claim_stream_writer()
        a8._stream_handoff_hold.feed("[")
        b_done.set()
    t_b = threading.Thread(target=_writer_b)
    t_b.start()
    t_b.join()
    assert b_done.is_set()
    settle_handoff_hold(a8, deliver=True)
    assert a8._stream_handoff_hold.release() == "["


def test_bedrock_after_first_fences_reentrant_replacement_claim():
    """Bedrock _after_first must revalidate its own writer token after on_first_delta."""
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _BedrockStream

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    seen = []
    agent.stream_delta_callback = seen.append
    bs = _BedrockStream(agent, {"model": "test/model"}, on_first_delta=agent._claim_stream_writer)
    bs._writer_token = agent._claim_stream_writer()
    bs._after_first(agent._fire_stream_delta)("OLD")
    assert seen == []
    assert agent._current_streamed_assistant_text == ""


def test_non_claiming_delivery_atomic_transform_snapshot_preserves_replacement_scrubber(monkeypatch):
    """A non-claiming thread paused before transform lookup must not feed stale <think> into a replacement scrubber."""
    import threading
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    display, reasoning = [], []
    agent.stream_delta_callback = display.append
    agent.reasoning_callback = reasoning.append
    agent._retire_stream_writer()

    orig_snapshot = agent._snapshot_stream_transforms
    entered, proceed = threading.Event(), threading.Event()
    paused = {"done": False}

    def _paused_snapshot(pinned, entry_gen):
        if not paused["done"]:
            paused["done"] = True
            entered.set()
            proceed.wait(timeout=5)
        return orig_snapshot(pinned, entry_gen)

    monkeypatch.setattr(agent, "_snapshot_stream_transforms", _paused_snapshot)
    t_old = threading.Thread(target=agent._fire_stream_delta, args=("<think>old reasoning",))
    t_old.start()
    assert entered.wait(timeout=5)
    agent._claim_stream_writer()
    proceed.set()
    t_old.join(timeout=5)
    agent._fire_stream_delta("NEW VISIBLE")
    assert display == ["NEW VISIBLE"]
    assert reasoning == []
    assert agent._current_streamed_assistant_text == "NEW VISIBLE"


def test_non_claiming_codex_commentary_fences_reentrant_replacement_claim():
    """Non-claiming _fire_streamed_codex_commentary must not contaminate replacement dedup state."""
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    agent._retire_stream_writer()

    def _cb(visible, *, already_streamed=False):
        agent._claim_stream_writer()

    agent.interim_assistant_callback = _cb
    agent._fire_streamed_codex_commentary("stale commentary")
    assert agent._interim_text_was_delivered("stale commentary") is False


def test_non_claiming_tail_flush_and_commentary_transform_fence_reentrant_claim(monkeypatch):
    """Explicit pinned_token=None must not re-read TLS after a same-thread reentrant replacement claim."""
    from run_agent import AIAgent

    # 1. Non-claiming scrubber-tail flush callback claims replacement:
    a1 = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    a1._retire_stream_writer()
    a1._fire_stream_delta("<")
    a1.stream_delta_callback = lambda t: a1._claim_stream_writer() if t == "<" else None
    a1._reset_stream_delivery_tracking()
    assert a1._current_streamed_assistant_text == ""

    # 2. Non-claiming commentary transformation claims replacement before _deliver_interim():
    a2, seen2 = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    ), []
    a2._retire_stream_writer()
    a2.interim_assistant_callback = lambda visible, *, already_streamed=False: seen2.append(visible)
    orig_vis = a2._visible_commentary

    def _claiming_vis(text):
        a2._claim_stream_writer()
        return orig_vis(text)

    monkeypatch.setattr(a2, "_visible_commentary", _claiming_vis)
    a2._fire_streamed_codex_commentary("old")
    assert seen2 == []
    assert a2._interim_text_was_delivered("old") is False


def test_replay_claim_with_implicit_attempt_id_registers_writer_token_for_cancel():
    """claim_writer_for_attempt(call, None) must resolve current attempt id so cancel fences 2nd sink & accumulator."""
    import threading
    from types import SimpleNamespace
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._delivered_text_parts = []
    call._pending_reconnect_marker = None
    call.result = {"partial_tool_names": []}
    call.provider_tool_in_flight = {"yes": False}
    call.prompt_progress = {"progress": None}
    call.first_delta_fired = {"done": True}
    call.on_first_delta = None
    call.deltas_were_sent = {"yes": False}
    call._quiet = lambda fn, *args: fn(*args)
    call._start_stream_attempt()

    sinks = []
    agent.stream_delta_callback = lambda t: (sinks.append("display"), call._cancel_current_stream_attempt("cancel_in_display"))
    agent._stream_callback = lambda t: sinks.append("TTS")
    resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="late", reasoning_content=None, reasoning=None))])
    call._replay_final_response(resp, stream_attempt_id=None)
    assert 1 in call.stream_attempt_state["writer_tokens"]
    assert sinks == ["display"]
    assert agent._current_streamed_assistant_text == ""


def test_reconnect_marker_and_watchdog_cancel_preserve_lock_order_without_deadlock():
    """Concurrent _drain_reconnect_marker and _cancel_current_stream_attempt must never deadlock."""
    import threading
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._delivered_text_parts = []
    call._pending_reconnect_marker = None
    call.result = {"partial_tool_names": []}
    call.provider_tool_in_flight = {"yes": False}
    call.prompt_progress = {"progress": None}
    call.first_delta_fired = {"done": True}
    call.on_first_delta = None
    call.deltas_were_sent = {"yes": False}
    call._quiet = lambda fn, *args: fn(*args)
    call._start_stream_attempt()
    call._claim_attempt_writer(1)
    call._pending_reconnect_marker = "\n\nmarker"
    agent.stream_delta_callback = lambda _t: None

    # Wrap both locks to verify stream_attempt_lock is NEVER acquired while _stream_writer_lock is held
    # (fails deterministically if lock order is ever inverted) and force concurrent cancellation:
    orig_wlock = agent._stream_writer_lock
    orig_alock = call.stream_attempt_lock
    wlock_owner = [None]
    wlock_held_by_worker_when_alock_entered = []
    worker_entered_attempt = threading.Event()
    allow_worker_continue = threading.Event()

    class _ObservedLock:
        def __init__(self, inner, *, on_enter=None, owner_slot=None):
            self._inner = inner
            self._on_enter = on_enter
            self._owner_slot = owner_slot

        def __enter__(self):
            if self._on_enter is not None:
                self._on_enter()
            self._inner.acquire()
            if self._owner_slot is not None:
                self._owner_slot[0] = threading.current_thread()
            return self

        def __exit__(self, *exc):
            if self._owner_slot is not None:
                self._owner_slot[0] = None
            self._inner.release()
            return False

    call.stream_attempt_lock = _ObservedLock(
        orig_alock,
        on_enter=lambda: (
            wlock_held_by_worker_when_alock_entered.append(wlock_owner[0] is threading.current_thread()),
            worker_entered_attempt.set(),
            allow_worker_continue.wait(timeout=5),
        ) if threading.current_thread().name == "marker-worker" else None,
    )
    agent._stream_writer_lock = _ObservedLock(orig_wlock, owner_slot=wlock_owner)

    t_worker = threading.Thread(target=call._drain_reconnect_marker, args=(1,), name="marker-worker")
    t_cancel = threading.Thread(target=call._cancel_current_stream_attempt, args=("race",), name="watchdog-cancel")
    t_worker.start()
    assert worker_entered_attempt.wait(timeout=5)
    t_cancel.start()
    allow_worker_continue.set()
    t_worker.join(timeout=5)
    t_cancel.join(timeout=5)
    assert not t_worker.is_alive(), "Deadlock in _drain_reconnect_marker"
    assert not t_cancel.is_alive(), "Deadlock in _cancel_current_stream_attempt"
    assert wlock_held_by_worker_when_alock_entered and not any(wlock_held_by_worker_when_alock_entered)


def test_unmask_probe_replay_not_killed_by_stale_watchdog_after_long_probe(monkeypatch):
    """Recovery rebases stale and lifetime clocks on probe return: replay gets a fresh finite budget
    (abandonable if wedged), and neither replay nor post-replay tail flush is killed by expired clocks."""
    import threading
    import time
    from types import SimpleNamespace
    import agent.chat_completion_helpers as cch
    from agent.stream_max_lifetime import StreamLifetime
    from run_agent import AIAgent

    def _make_probe_call():
        a = AIAgent(
            api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
            quiet_mode=True, skip_context_files=True, skip_memory=True,
        )
        c = cch._StreamingCall.__new__(cch._StreamingCall)
        c.agent = a
        c.api_kwargs = {"model": "test/model", "messages": []}
        c.clients = SimpleNamespace(close_once=lambda *ar, **kw: None)
        c.stream_attempt_lock = threading.Lock()
        c.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
        c._request_cancelled = {"value": False}
        c._delivered_text_parts = []
        c._pending_reconnect_marker = None
        c.result = {"response": None, "error": None, "partial_tool_names": []}
        c.provider_tool_in_flight = {"yes": False}
        c.prompt_progress = {"progress": None}
        c.first_delta_fired = {"done": True}
        c.on_first_delta = None
        c.deltas_were_sent = {"yes": False}
        c._quiet = lambda fn, *ar: fn(*ar)
        c._probe_receipt_key = None
        c._request_route = c._live_route()
        c._stream_stale_timeout = 180.0
        c._stale_counted_attempts = set()
        c._released_attempt = 0
        c._kill_count = 0
        c._attempt_stream_response = None
        c._lifetime = StreamLifetime(180.0)
        c._lifetime.attempt = 1
        c._lifetime.started = time.time() - 190.0  # genuinely expired lifetime clock
        c._call_done = threading.Event()
        c._probe_in_flight = False
        c.last_chunk_time = {"t": time.time() - 190.0}  # genuinely expired stale clock
        c._start_stream_attempt()
        return a, c

    # Positive control: unprotected expired lifetime clock DOES cancel attempt 1:
    _a0, c0 = _make_probe_call()
    c0._check_stream_lifetime()
    assert 1 in c0.stream_attempt_state["cancelled"]

    # Recovery path: expired stale + lifetime clocks are rebased atomically when probe returns;
    # replay sees finite timeout=180.0 and _probe_in_flight=False (abandonable if wedged), while
    # stale/lifetime ticks during replay and before _call_done preserve both text and buffered '<' tail:
    agent, call = _make_probe_call()
    seen, observed_during_replay = [], {}
    agent.stream_delta_callback = seen.append
    probe_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer <", reasoning_content=None, reasoning=None))])
    monkeypatch.setattr(cch, "interruptible_api_call", lambda *a, **kw: probe_resp)
    orig_replay = call._replay_final_response

    def _replay_after_watchdog_ticks(final_response, stream_attempt_id=None):
        observed_during_replay["probe_in_flight"] = call._probe_in_flight
        observed_during_replay["stale_timeout"] = call._stream_stale_timeout
        call._kill_stale_stream(190.0, attempt=1)
        call._check_stream_lifetime()
        return orig_replay(final_response, stream_attempt_id)

    monkeypatch.setattr(call, "_replay_final_response", _replay_after_watchdog_ticks)
    assert call._issue_unmask_probe(RuntimeError("500"), stream_attempt_id=1) is True
    # Post-replay lifetime tick before _call_done must NOT supersede writer or discard buffered '<' tail:
    call._check_stream_lifetime()
    agent._reset_stream_delivery_tracking()
    assert observed_during_replay == {"probe_in_flight": False, "stale_timeout": 180.0}
    assert seen == ["answer ", "<"]
    assert 1 not in call.stream_attempt_state["cancelled"]
    assert call.deltas_were_sent["yes"] is True
    assert call._delivered_visible_text() == "answer"


def test_suppressed_tool_text_tail_flush_never_leaks_to_secondary_callback():
    """Buffered benign tail from suppressed tool-turn text must flush only to primary callback, and a
    superseded worker must not suppress a replacement writer's secondary tail."""
    import threading
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    primary, secondary = [], []
    agent.stream_delta_callback = primary.append
    agent._stream_callback = secondary.append
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 0, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._delivered_text_parts = []
    call._pending_reconnect_marker = None
    call.result = {"partial_tool_names": []}
    call.provider_tool_in_flight = {"yes": False}
    call.prompt_progress = {"progress": None}
    call.first_delta_fired = {"done": True}
    call.on_first_delta = None
    call.deltas_were_sent = {"yes": False}
    call._quiet = lambda fn, *args: fn(*args)
    call._start_stream_attempt()
    call._claim_attempt_writer(1)
    call._route_suppressed_text("example <")
    agent._reset_stream_delivery_tracking()
    assert primary == ["example ", "<"]
    assert secondary == []

    # Negative control: superseded worker calling _scrub_active_stream_delta must not suppress replacement's secondary tail:
    primary.clear()
    secondary.clear()
    old_done, new_ready, stale_done = threading.Event(), threading.Event(), threading.Event()
    def _new_writer():
        agent._claim_stream_writer()
        agent._fire_stream_delta("new <")
        new_ready.set()
        assert stale_done.wait(timeout=5)
        agent._reset_stream_delivery_tracking()
    def _stale_scrub():
        agent._claim_stream_writer()
        t_new = threading.Thread(target=_new_writer)
        t_new.start()
        assert new_ready.wait(timeout=5)
        assert agent._scrub_active_stream_delta("stale <") == ""
        stale_done.set()
        t_new.join(timeout=5)
        old_done.set()
    t_old = threading.Thread(target=_stale_scrub)
    t_old.start()
    t_old.join(timeout=5)
    assert old_done.is_set()
    assert primary == ["new ", "<"]
    assert secondary == ["new ", "<"]


def test_unfenced_zero_token_preserves_reset_and_suppressed_recording_after_retire():
    """Unfenced fallback token 0 (failed legacy claim) must not be treated as a superseded pinned token."""
    import threading
    from run_agent import AIAgent
    from agent.chat_completion_helpers import _StreamingCall

    agent = AIAgent(
        api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True,
    )
    agent._retire_stream_writer()
    agent._current_streamed_assistant_text = "stale"
    call = _StreamingCall.__new__(_StreamingCall)
    call.agent = agent
    call.stream_attempt_lock = threading.Lock()
    call.stream_attempt_state = {"current": 1, "cancelled": set(), "discarded_chunks": 0, "discarded_bytes": 0, "writer_tokens": {}}
    call._request_cancelled = {"value": False}
    call._delivered_text_parts = []
    call._writer_token = 0  # unfenced fallback token
    call.deltas_were_sent = {"yes": False}
    call._quiet = lambda fn, *args: fn(*args)

    call._reset_attempt_delivery_tracking(discard_pending=True)
    assert agent._current_streamed_assistant_text == ""
    seen = []
    agent.stream_delta_callback = seen.append
    call._route_suppressed_text("clean")
    assert seen == ["clean"]
    assert agent._current_streamed_assistant_text == "clean"
