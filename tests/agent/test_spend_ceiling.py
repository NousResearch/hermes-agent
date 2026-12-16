"""Invocation-scoped spend ceiling: stop before the next call, fail closed on unknown pricing, distinct exits."""

from types import SimpleNamespace

import pytest

from agent import spend_ceiling
from hermes_cli.turn_exit import turn_exit_code


def _agent(spent=0.0, status="estimated", ceiling=0.05, strict=False):
    agent = SimpleNamespace(model="ci-model", provider="custom", base_url="http://127.0.0.1:1/v1", api_key="k",
                            session_estimated_cost_usd=0.0, session_cost_status=status)
    spend_ceiling.bind(agent, ceiling, strict)
    agent.session_estimated_cost_usd = spent  # spent by this invocation, after the bind
    return agent


def _stopped(stop):
    reason, message, report = stop
    return turn_exit_code({"final_response": message, "turn_exit_reason": reason, "completed": False,
                           "spend_ceiling": report}, kanban_worker=False)


def test_ceiling_stops_before_the_next_call_with_its_own_exit(monkeypatch):
    monkeypatch.setattr("agent.usage_pricing.has_known_pricing", lambda *a, **k: True)
    assert spend_ceiling.stop_before_call(_agent(spent=0.04), 2) is None
    assert spend_ceiling.stop_before_call(_agent(spent=9.0, ceiling=None), 9) is None  # no flag: no ceiling
    stop = spend_ceiling.stop_before_call(_agent(spent=0.06), 3)
    assert stop[0] == spend_ceiling.CEILING_EXIT_REASON
    assert stop[2]["overshoot_usd"] == pytest.approx(0.01) and stop[2]["model_calls"] == 3
    assert _stopped(stop) == spend_ceiling.SPEND_CEILING_EXIT_CODE == 6


def test_unknown_pricing_fails_closed_only_when_required(monkeypatch):
    monkeypatch.setattr("agent.usage_pricing.has_known_pricing", lambda *a, **k: False)
    assert spend_ceiling.stop_before_call(_agent(status="unknown"), 0) is None  # not required: runs, unmeasured
    refused = spend_ceiling.stop_before_call(_agent(status="unknown", strict=True), 0)
    assert refused[0] == spend_ceiling.UNPRICED_EXIT_REASON and refused[2]["stop"] == "unpriced"
    assert _stopped(refused) == spend_ceiling.UNPRICED_EXIT_CODE == 5
    # Metering that turns unknown mid-run (e.g. a fallback route with no price) also stops a strict run.
    assert spend_ceiling.stop_before_call(_agent(spent=0.01, status="unknown", strict=True), 2)[2]["stop"] == "unpriced"


def test_strict_ceiling_checks_the_route_before_every_attempt_retries_included(monkeypatch):
    """A fallback inside the retry loop moves the route after the loop gate priced it: the transport's
    per-attempt hook stops before the request, with the ceiling's report, and hands back to the gate."""
    from agent.turn_api_call import perform_api_call
    from agent.turn_retry_state import TurnRetryState

    agent = _agent(spent=0.01, strict=True)  # call 1 answered on a priced route
    agent.session_api_calls = 1
    agent.model = "unpriced-fallback"  # the retry loop's fallback activation switched the route
    agent._disable_streaming, agent._has_pending_redirect = True, lambda: False
    priced = {"ci-model"}
    monkeypatch.setattr("agent.usage_pricing.has_known_pricing", lambda model, **k: model in priced)
    assert spend_ceiling.stop_before_call(agent, 1)[2]["cause"] == "route_unpriced"  # the loop gate, call > 0

    def _dispatch(*a, **k):
        raise AssertionError("a request was dispatched on an unpriced route")

    monkeypatch.setattr("hermes_cli.middleware.run_llm_execution_middleware", _dispatch)
    retry = TurnRetryState()
    verdict = perform_api_call(
        agent, api_kwargs={}, _original_api_kwargs={}, _llm_middleware_trace=[], _moa_prepared_request=None,
        _retry=retry, thinking_spinner=None, retry_count=1, api_call_count=1, api_request_id="t:api:1",
        effective_task_id="t", turn_id="t", interrupted=False)
    assert verdict.action == "break" and retry.restart_with_rebuilt_messages
    assert verdict._turn_exit_reason == spend_ceiling.UNPRICED_EXIT_REASON
    assert verdict.spend_ceiling_report["cause"] == "route_unpriced"


def test_a_usage_less_response_is_unmetered_even_after_a_priced_one(monkeypatch):
    """Accounting marks a response without usage unknown, so a strict run stops before the next request."""
    from agent.turn_usage import record_response_usage

    monkeypatch.setattr("agent.usage_pricing.has_known_pricing", lambda *a, **k: True)
    agent = _agent(spent=0.01, strict=True)  # the previous response was priced ("estimated")
    agent.session_api_calls, agent.context_compressor = 1, SimpleNamespace()
    assert spend_ceiling.stop_before_call(agent, 1) is None
    record_response_usage(agent, SimpleNamespace(usage=None), messages=[], api_call_count=2, api_duration=0.1,
                          compression_attempts=0, max_compression_attempts=3)
    assert agent.session_cost_status == "unknown"
    stop = spend_ceiling.stop_before_call(agent, 2)
    assert stop[2]["cause"] == "response_unmetered" and _stopped(stop) == spend_ceiling.UNPRICED_EXIT_CODE
