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


_LOCAL, _CLOUD = "http://127.0.0.1:8080/v1", "https://cloud.example/v1"


def _aggregator_call_llm(outcomes):
    """``call_llm`` double whose physical attempts run through the real relay funnel: the configured local
    endpoint first, then the cloud fallback, each ``(base_url, model, ok)``; raises when none answers."""
    from agent import auxiliary_client as aux

    def call_llm(*, task, messages, **_kw):
        with aux._relay_aux_call_scope((task,), {}):
            for base_url, model, ok in outcomes:
                def create(request, ok=ok, model=model):
                    if not ok:
                        raise _Down(f"{model} unavailable")
                    return SimpleNamespace(model=model, usage=None, choices=[SimpleNamespace(
                        message=SimpleNamespace(content="done", role="assistant"), finish_reason="stop")])
                try:
                    return aux._relay_sync_completion(SimpleNamespace(base_url=base_url),
                                                      {"model": model, "messages": messages}, provider="p", create=create)
                except _Down as exc:
                    last = exc
            raise last
    return call_llm


def _aggregator_turn(monkeypatch, outcomes):
    """One MoA acting request the way the turn loop drives it: dispatch, send, then its one note."""
    from agent.where_ran import begin_dispatch, note_failed_attempt, note_model_call, take_dispatch_route

    monkeypatch.setattr(moa_loop, "call_llm", _aggregator_call_llm(outcomes))
    monkeypatch.setattr(moa_loop, "_slot_runtime", lambda slot: {"provider": "p", "model": slot["model"], "base_url": _LOCAL})
    agent = SimpleNamespace(session_id=f"moa-agg-{uuid.uuid4().hex}", provider="moa", model="preset", base_url="")
    agent.client = facade = moa_loop.MoAChatCompletions("default", agent=agent)
    facade._pending_trace = None
    prepared = {"guidance": None, "aggregator": {"provider": "p", "model": "agg-local"}, "aggregator_temperature": None,
                "messages": [{"role": "user", "content": "q"}]}
    begin_dispatch(agent)
    try:
        facade._call_prepared_aggregator(prepared, {"tools": None})
    except _Down:
        note_failed_attempt(agent)
    else:
        model, base_url = take_dispatch_route(agent)
        note_model_call(agent.session_id, kind="planner", model=model, base_url=base_url, ok=True)
    return {(s.name, s.host): (s.calls, s.failed, s.place.value) for s in receipt(agent.session_id).steps}


def test_aggregator_fallback_lists_each_failed_attempt_and_the_cloud_endpoint_that_answered(monkeypatch):
    steps = _aggregator_turn(monkeypatch, [(_LOCAL, "agg-local", False), (_LOCAL, "agg-local", False),
                                           (_CLOUD, "agg-cloud", True)])
    assert steps == {("agg-local", "127.0.0.1"): (0, 2, "device"), ("agg-cloud", "cloud.example"): (1, 0, "cloud")}


def test_aggregator_that_never_answers_lists_each_attempt_once(monkeypatch):
    steps = _aggregator_turn(monkeypatch, [(_LOCAL, "agg-local", False), (_CLOUD, "agg-cloud", False)])
    assert steps == {("agg-local", "127.0.0.1"): (0, 1, "device"), ("agg-cloud", "cloud.example"): (0, 1, "cloud")}
