"""Every failed main-loop request lands on the "where this session ran" receipt exactly once, on the route
it was sent to: refusals the loop never sees as errors, unusable (invalid, truncated) replies, and streaming
re-issues the loop sees as one; a request refused before it left is no attempt at all."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import chat_completion_helpers as h
from agent.turn_retry_state import TurnRetryState
from agent.turn_truncation import handle_content_policy_refusal
from agent.where_ran import Verdict, begin_dispatch, note_failed_attempt, note_model_call, receipt

_PRIMARY = "https://api.primary-cloud.test/v1"
_FALLBACK = "https://api.fallback-cloud.test/v1"
_LOCAL = "http://127.0.0.1:8080/v1"


def _failed_by_route(sid: str) -> dict[str, int]:
    return {step.name: step.failed for step in receipt(sid).steps if step.failed}


class _HttpErr(Exception):
    def __init__(self, status: int, text: str = "something went wrong"):
        super().__init__(f"Error code: {status} - {text}")
        self.status_code = status


def _refusal_agent(sid: str):
    agent = MagicMock()
    agent.session_id, agent.model, agent.base_url = sid, "primary-model", _PRIMARY
    agent.api_mode, agent.provider, agent.log_prefix = "chat_completions", "custom", ""
    agent._extract_reasoning.return_value = ""
    agent._has_pending_fallback.return_value = True

    def _switch(**_kw):  # the fallback re-points the agent, as _try_activate_fallback does
        agent.model, agent.base_url = "fallback-model", _FALLBACK
        return True

    agent._try_activate_fallback.side_effect = _switch
    begin_dispatch(agent)  # perform_api_call sent the refused request on the primary route
    return agent


def _http200_refusal(agent) -> None:
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="I can't help with that.", tool_calls=None, reasoning_content=None),
        finish_reason="content_filter")], usage=None, model="primary-model")
    verdict = handle_content_policy_refusal(
        agent, response, TurnRetryState(), thinking_spinner=None, messages=[], api_messages=[], api_kwargs={},
        active_system_prompt=None, conversation_history=[], api_call_count=1, effective_task_id="t", turn_id="u",
        api_request_id="r", api_start_time=0.0, retry_count=0, max_retries=0)
    assert verdict.action == "break"


def _filtered_partial_stream(agent) -> None:
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent, call.result = agent, {"response": None, "error": None, "partial_tool_names": []}
    agent._current_streamed_assistant_text = "partial answer"
    stub = call._partial_stream_stub(_HttpErr(400, "content_filter: the response was filtered"))
    assert stub._content_filter_terminated
    agent._try_activate_fallback()  # the loop's _content_filter_fallback, on the stub


@pytest.mark.parametrize("refusal", [_http200_refusal, _filtered_partial_stream], ids=["http200", "stream"])
def test_refused_request_is_a_failed_attempt_on_the_route_that_refused_it(refusal):
    """Neither refusal reaches record_response_usage or the turn's error handler, and the fallback re-points
    the agent: the refused request must already be on the receipt, under the PRIMARY route."""
    sid = f"test-{uuid.uuid4().hex}"
    refusal(_refusal_agent(sid))
    assert _failed_by_route(sid) == {"primary-model": 1}


def _streaming_call(sid: str, *, route_switched: bool = False):
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent = SimpleNamespace(
        session_id=sid, provider="custom", model="m", base_url=_PRIMARY, api_mode="chat_completions",
        _interrupt_requested=False, _is_provider_stream_parse_error=lambda e: False, _buffer_status=lambda t: None,
        _buffer_diagnostic_status=lambda t: None, _disable_streaming=False, _stream_5xx_probe_ts=None,
        _fire_stream_delta=lambda t: None, _log_stream_retry=lambda **k: None)
    begin_dispatch(call.agent)
    call.first_delta_fired, call.on_first_delta = {"done": True}, None
    call._stream_stale_timeout, call.api_kwargs = 180.0, {"model": "m", "messages": [], "stream": True}
    call.result = {"response": None, "error": None, "partial_tool_names": []}
    call.deltas_were_sent, call.provider_tool_in_flight = {"yes": False}, {"yes": False}
    call._request_cancelled = {"value": False}
    call.clients = SimpleNamespace(close_once=lambda reason: None, diag={})
    call._start_stream_attempt = lambda: 1
    call._close_managed_stream = lambda: None
    call._route_switched_under_request = lambda: route_switched
    call._call_wire = lambda attempt_id: (_ for _ in ()).throw(_HttpErr(503))
    if route_switched:
        call._handle_stream_error = lambda e, attempt, max_retries: True  # a retryable drop
    return call


def _probe_ok(agent, kwargs):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok", reasoning_content=None))])


def _probe_raises(status):
    def probe(agent, kwargs):
        raise _HttpErr(status, "real validation message")
    return probe


@pytest.mark.parametrize(("probe", "route_switched", "failed"), [
    (_probe_ok, False, 1),            # stream failed, probe answered: one failure (the success is noted on usage)
    (_probe_raises(400), False, 2),   # stream failed, probe failed with the real 4xx: two failed requests
    (_probe_raises(502), False, 2),   # stream failed, probe failed too: two failed requests
    (_probe_ok, True, 1),             # retryable drop handed back after /model: the loop notes it, nobody else
], ids=["probe-ok", "probe-4xx", "probe-5xx", "route-switched"])
def test_each_streaming_request_is_noted_once(monkeypatch, probe, route_switched, failed):
    monkeypatch.setattr(h, "interruptible_api_call", probe)
    monkeypatch.setattr(h, "_with_stream_emitters", lambda agent, run: run())
    sid = f"test-{uuid.uuid4().hex}"
    call = _streaming_call(sid, route_switched=route_switched)
    call._call()
    if call.result["error"] is not None:
        note_failed_attempt(call.agent)  # what turn_api_error.handle_api_error does with a propagated error
    assert _failed_by_route(sid) == {"m": failed}


def _cloud_then_local_agent(sid: str):
    agent = _refusal_agent(sid)
    agent._fallback_index, agent._fallback_chain = 0, [{"provider": "local"}]
    agent.quiet_mode, agent.verbose_logging = True, False

    def _to_local(**_kw):
        agent.model, agent.base_url = "local-model", _LOCAL
        return True

    agent._try_activate_fallback.side_effect = _to_local
    return agent


def _check(agent, **kw):
    from agent.turn_response_check import check_api_response
    state = dict(
        _retry=TurnRetryState(), thinking_spinner=None, messages=[], api_messages=[], api_kwargs={},
        active_system_prompt=None, conversation_history=[], finish_reason=None, retry_count=0, max_retries=3,
        compression_attempts=0, max_compression_attempts=3, length_continue_retries=0, truncated_response_parts=[],
        truncated_tool_call_retries=0, current_turn_user_idx=0, api_call_count=1, api_request_id="r",
        api_start_time=0.0, effective_task_id="t", turn_id="u", _preflight_compression_blocked=False,
        _last_preflight_pressure=None)
    return check_api_response(agent, **(state | kw))


@pytest.mark.parametrize("reply", ["empty_choices", "truncated"])
def test_unusable_cloud_reply_then_local_fallback_never_reads_local(monkeypatch, reply):
    """An HTTP-200 reply the loop cannot use (no choices, or cut off at the output cap) never reaches
    record_response_usage. If it is not on the receipt, a local fallback's answer makes the session read as
    local-only although the conversation was sent to the cloud."""
    import agent.conversation_loop as loop
    import agent.turn_response_check as rc
    import agent.turn_recovery as rec

    monkeypatch.setattr(loop, "_arm_fallback_restart", lambda agent, msgs, prompt, retry: prompt)
    monkeypatch.setattr(rc, "end_auth_episodes", lambda agent: None)
    if reply == "empty_choices":
        monkeypatch.setattr(rec, "validate_response_shape", lambda agent, r: (True, ["response.choices is empty"]))
        response = SimpleNamespace(choices=[], usage=None, model="primary-model", error=None)
    else:
        monkeypatch.setattr(rec, "validate_response_shape", lambda agent, r: (False, []))
        monkeypatch.setattr(rc, "_derive_finish_reason", lambda agent, r, m: "length")

        def _truncation_then_fallback(agent, *a, **k):
            agent._try_activate_fallback()
            return SimpleNamespace(action="break", result=None, messages=[], length_continue_retries=0,
                                   truncated_response_parts=[], truncated_tool_call_retries=0, retry_count=0,
                                   compression_attempts=0)
        monkeypatch.setattr(rc, "recover_from_truncation", _truncation_then_fallback)
        response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")], usage=None, model="primary-model")
    sid = f"test-{uuid.uuid4().hex}"
    agent = _cloud_then_local_agent(sid)
    assert _check(agent, response=response).action == "break"
    assert agent.base_url == _LOCAL  # the fallback took over
    note_model_call(sid, kind="planner", model="local-model", base_url=_LOCAL, ok=True)  # it answers locally
    assert _failed_by_route(sid) == {"primary-model": 1}
    assert receipt(sid, transcript_model_calls=1).verdict is Verdict.CLOUD


def test_dispatch_is_noted_once_on_the_route_it_left_on(monkeypatch):
    """A route switch after dispatch (``/model``, a fallback) never moves the request's note to the new route,
    two handlers never note one request twice, and the stale-call breaker's refusal sent nothing."""
    from agent.turn_usage import record_response_usage

    def _agent(sid):
        return SimpleNamespace(session_id=sid, model="primary-model", base_url=_PRIMARY, provider="custom")

    # Breaker open: the call is refused before any request leaves, then reaches the turn's error handler.
    monkeypatch.setenv("HERMES_STREAM_STALE_GIVEUP", "2")
    breaker = _agent(f"test-{uuid.uuid4().hex}")
    breaker._consecutive_stale_streams = 2
    begin_dispatch(breaker)
    with pytest.raises(RuntimeError, match="consecutive stale attempts"):
        h._check_stale_giveup(breaker)
    note_failed_attempt(breaker)
    assert receipt(breaker.session_id).verdict is Verdict.NOTHING

    # Failed after the user switched to a local model mid-request: noted on the cloud route, once.
    import agent.turn_api_call as call_phase
    from hermes_cli import middleware

    def _switched_then_failed(api_kwargs, send, **_kw):
        failed.model, failed.base_url = "local-model", _LOCAL  # /model lands while the request is in flight
        raise _HttpErr(503)

    monkeypatch.setattr(call_phase, "_should_stream", lambda agent: False)
    monkeypatch.setattr(call_phase, "bind_turn_trace", lambda agent: None)
    monkeypatch.setattr(middleware, "run_llm_execution_middleware", _switched_then_failed)
    failed = _agent(f"test-{uuid.uuid4().hex}")
    failed.platform, failed.api_mode, failed._has_pending_redirect = "", "chat_completions", lambda: False
    with pytest.raises(_HttpErr):
        call_phase.perform_api_call(
            failed, api_kwargs={}, _original_api_kwargs={}, _llm_middleware_trace=[], _moa_prepared_request=None,
            _retry=TurnRetryState(), thinking_spinner=None, retry_count=0, api_call_count=1, api_request_id="r",
            effective_task_id="t", turn_id="u", interrupted=False)
    note_failed_attempt(failed)  # turn_api_error.handle_api_error
    note_failed_attempt(failed)  # a second handler on the same request adds nothing
    assert _failed_by_route(failed.session_id) == {"primary-model": 1}

    # An interrupted call or a reply discarded for a redirect bypasses both normal handlers.
    # Count it now, not when a later request fails to build (possibly in a different chat).
    for crossed in (False, True):
        dropped = _agent(f"test-{uuid.uuid4().hex}")
        dropped.thinking_callback = None
        dropped.platform, dropped.api_mode = "", "chat_completions"
        dropped._has_pending_redirect = lambda crossed=crossed: crossed
        dropped.clear_interrupt = lambda **kwargs: True

        def discard(*args, redirect=crossed, **kwargs):
            if redirect:
                return SimpleNamespace()
            raise InterruptedError

        monkeypatch.setattr(middleware, "run_llm_execution_middleware", discard)
        try:
            verdict = call_phase.perform_api_call(
                dropped, api_kwargs={}, _original_api_kwargs={}, _llm_middleware_trace=[], _moa_prepared_request=None,
                _retry=TurnRetryState(), thinking_spinner=None, retry_count=0, api_call_count=1, api_request_id="r",
                effective_task_id="t", turn_id="u", interrupted=False)
        except InterruptedError:
            assert not crossed
        else:
            assert crossed and verdict.action == "break"
        assert _failed_by_route(dropped.session_id) == {"primary-model": 1}
        dropped.session_id = f"test-{uuid.uuid4().hex}"
        note_failed_attempt(dropped)
        assert receipt(dropped.session_id).verdict is Verdict.NOTHING

    # Answered after the switch: the answer came from the cloud route it was sent on.
    answered = MagicMock()
    answered.session_id, answered.model, answered.base_url, answered.session_api_calls = (
        f"test-{uuid.uuid4().hex}", "primary-model", _PRIMARY, 0)
    begin_dispatch(answered)
    answered.model, answered.base_url = "local-model", _LOCAL
    record_response_usage(answered, SimpleNamespace(usage=None), messages=[], api_call_count=1, api_duration=0.1,
                          compression_attempts=0, max_compression_attempts=3)
    assert [(s.name, s.host, s.calls) for s in receipt(answered.session_id).steps] == [
        ("primary-model", "api.primary-cloud.test", 1)]
