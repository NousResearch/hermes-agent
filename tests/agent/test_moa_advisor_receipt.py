"""Each MoA advisor's own estimate lands on its /usage receipt entry, so the entries add up to the turn's total."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from agent import moa_loop, relay_runtime
from agent.auxiliary_hooks import run_with_aux_hooks
from agent.usage_pricing import CanonicalUsage
from agent.where_ran import note_model_call, receipt

_PRICES = {"adv-a": 0.01, "adv-b": 0.02}
_HOST = "https://advisors.example/v1"


class _Down(RuntimeError):
    pass


def _attempt(model: str, *, fail: bool = False):
    def call():
        if fail:
            raise _Down(f"{model} unavailable")
        return SimpleNamespace(model=model, usage=None, choices=[
            SimpleNamespace(message=SimpleNamespace(content=f"advice from {model}", role="assistant"), finish_reason="stop")])
    return run_with_aux_hooks(call, aux_task="moa_reference", metadata={}, client=SimpleNamespace(base_url=_HOST),
                              kwargs={}, provider="p", model=model, api_mode="chat_completions")


def _fake_call_llm(*, task, model, **_kw):
    """adv-b's first attempt fails and its fallback answers; adv-c never answers."""
    assert task == "moa_reference"
    if model == "adv-b":
        with pytest.raises(_Down):
            _attempt(model, fail=True)
    return _attempt(model, fail=model == "adv-c")


@pytest.fixture
def sid(monkeypatch):
    session_id = f"moa-receipt-{uuid.uuid4().hex}"
    turn = SimpleNamespace(lease=SimpleNamespace(session_id=session_id, platform="cli"), task_id="t", turn_id="u")
    monkeypatch.setattr(relay_runtime, "current_turn", lambda: turn)
    monkeypatch.setattr(moa_loop, "call_llm", _fake_call_llm)
    monkeypatch.setattr(moa_loop, "_slot_runtime", lambda slot: {"provider": "p", "model": slot["model"], "base_url": _HOST})
    monkeypatch.setattr(moa_loop, "_trim_messages_for_reference", lambda messages, *a, **k: messages)
    monkeypatch.setattr(moa_loop, "_slot_request_headers", lambda runtime, agent=None: None)
    monkeypatch.setattr(moa_loop, "_price_reference_response",
                        lambda response, slot, runtime: (CanonicalUsage(), _PRICES[slot["model"]], "estimated", "test"))
    return session_id


def test_advisor_estimates_add_up_to_the_turn_total(sid):
    slots = [{"provider": "p", "model": m} for m in ("adv-a", "adv-b", "adv-c")]
    outputs = moa_loop._run_references_parallel(slots, [{"role": "user", "content": "q"}])
    _usage, fanout_cost = moa_loop._sum_reference_accounting(outputs)
    # The acting (aggregator) request, as the main loop notes it.
    note_model_call(sid, kind="planner", model="agg", base_url=_HOST, ok=True, cost_usd=0.01, cost_status="estimated")

    steps = {(s.kind, s.name): s for s in receipt(sid).steps}
    advisors = {name: (s.calls, s.failed, round(s.cost_usd, 6)) for (kind, name), s in steps.items() if kind == "auxiliary"}
    assert advisors == {"adv-a": (1, 0, 0.01), "adv-b": (1, 1, 0.02), "adv-c": (0, 1, 0.0)}
    assert round(steps[("planner", "agg")].cost_usd, 6) == 0.01
    assert round(fanout_cost, 6) == 0.03
    assert round(sum(s.cost_usd for s in steps.values()), 6) == round(0.01 + fanout_cost, 6) == 0.04


def test_aggregator_receipt_uses_only_the_route_resolved_for_this_dispatch():
    from agent.where_ran import begin_dispatch, note_failed_attempt, take_dispatch_route

    client = SimpleNamespace(last_aggregator_route={"model": "old", "base_url": "https://old.example"})
    agent = SimpleNamespace(client=client, session_id=uuid.uuid4().hex, provider="moa", model="preset",
                            base_url="http://127.0.0.1")
    begin_dispatch(agent)
    client.last_aggregator_route = {"model": "agg", "base_url": _HOST}
    assert take_dispatch_route(agent) == ("agg", _HOST)
    begin_dispatch(agent)
    client.last_aggregator_route = {"model": "retry", "base_url": "https://retry.example"}
    agent.client = None  # route switched before the error reached the turn loop
    note_failed_attempt(agent)
    step, = receipt(agent.session_id).steps
    assert (step.name, step.host, step.failed) == ("retry", "retry.example", 1)
    agent.client = client
    begin_dispatch(agent)
    assert take_dispatch_route(agent) == ("preset", "")  # no new resolution, never reuse the last host

