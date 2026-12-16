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
