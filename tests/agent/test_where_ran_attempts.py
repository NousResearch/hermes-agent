"""Every failed main-loop request lands on the "where this session ran" receipt exactly once, on the route
it was sent to: refusals the loop never sees as errors, and streaming re-issues the loop sees as one."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import chat_completion_helpers as h
from agent.turn_retry_state import TurnRetryState
from agent.turn_truncation import handle_content_policy_refusal
from agent.where_ran import note_failed_attempt, receipt

_PRIMARY = "https://api.primary-cloud.test/v1"
_FALLBACK = "https://api.fallback-cloud.test/v1"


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
