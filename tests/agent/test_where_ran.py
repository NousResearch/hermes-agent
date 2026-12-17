"""Contracts for ``agent/where_ran.py``: the "where this session ran" receipt never claims more than was
observed, and a failed attempt is visible without an invented charge."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

from hypothesis import given, strategies as st

from agent.where_ran import (
    Verdict, link_child, note_model_call, note_tool_call, note_unseen_failure, receipt, receipt_lines, session_receipt,
)

_ENDPOINTS = {
    "device": "http://127.0.0.1:11434/v1",
    "network": "http://192.168.1.20:8000/v1",
    "cloud": "https://api.example-cloud.test/v1",
    "unknown": "",
}
_BACKENDS = {"device": "local", "unknown": "ssh", "cloud": "modal"}


def _sid() -> str:
    return f"test-{uuid.uuid4().hex}"


@given(
    planner=st.sampled_from(sorted(_ENDPOINTS)),
    side=st.lists(st.sampled_from(sorted(_ENDPOINTS)), max_size=3),
    child=st.lists(st.sampled_from(sorted(_ENDPOINTS)), max_size=2),
    hosts=st.lists(st.sampled_from(sorted(_BACKENDS)), max_size=3),
    web=st.booleans(),
)
def test_local_badge_only_when_every_observed_step_is_local(planner, side, child, hosts, web):
    """Any cloud step (planner, side task, subagent, tool host or web tool) makes it a cloud run; any unknown
    step keeps it from reading as local; local files plus a cloud planner is never local."""
    sid = _sid()
    places = [planner, *side, *child, *hosts] + (["cloud"] if web else [])
    note_model_call(sid, kind="planner", model="m", base_url=_ENDPOINTS[planner], ok=True)
    for i, place in enumerate(side):
        note_model_call(sid, kind="auxiliary", task=f"t{i}", model="a", base_url=_ENDPOINTS[place], ok=True)
    for place in child:
        kid = _sid()
        link_child(sid, kid)
        note_model_call(kid, kind="planner", model="c", base_url=_ENDPOINTS[place], ok=True)
    for place in hosts:
        note_tool_call(sid, "write_file", _BACKENDS[place])
    if web:
        note_tool_call(sid, "web_search")
    verdict = receipt(sid, transcript_model_calls=1, transcript_tool_calls=len(hosts) + web).verdict
    if "cloud" in places:
        assert verdict is Verdict.CLOUD
    elif "unknown" in places:
        assert verdict is Verdict.UNKNOWN
    else:
        assert verdict is Verdict.LOCAL


def test_failed_paid_attempt_stays_visible_without_a_charge_and_unrecorded_work_is_unknown():
    sid = _sid()
    cloud = _ENDPOINTS["cloud"]
    agent = SimpleNamespace(session_id=sid, model="paid-model", base_url=cloud)
    # A streamed attempt answered by the non-streaming re-issue never reaches the turn's retry loop: noted here.
    # One that propagates (an error left in the result) is noted once by the loop, not twice.
    assert note_unseen_failure(agent, {"error": None}, False) is False
    note_unseen_failure(agent, {"error": RuntimeError("503")}, False)
    rec = receipt(sid)
    (step,) = rec.steps
    assert (step.calls, step.failed, step.cost_usd) == (0, 1, 0.0)
    assert rec.verdict is Verdict.CLOUD  # it was sent to the cloud even though it failed
    text = "\n".join(receipt_lines(rec))
    assert "1 failed attempt(s), no charge recorded" in text and "billed" not in text

    note_model_call(sid, kind="planner", model="paid-model", base_url=cloud, ok=True, cost_usd=0.0125,
                    cost_status="estimated")
    (step,) = receipt(sid).steps
    assert (step.calls, step.failed, round(step.cost_usd, 4)) == (1, 1, 0.0125)
    assert "estimated" in "\n".join(receipt_lines(receipt(sid)))
    # A loopback URL can be a proxy for a paid service. Its address says nothing about the bill.
    proxy = _sid()
    note_model_call(proxy, kind="planner", model="m", base_url=_ENDPOINTS["device"], ok=True)
    assert "price unknown" in "\n".join(receipt_lines(receipt(proxy)))

    # A local-only session whose transcript holds turns this process never saw is not verified local.
    local = _sid()
    note_model_call(local, kind="planner", model="m", base_url=_ENDPOINTS["device"], ok=True)
    note_tool_call(local, "terminal", "local")
    history = [{"role": "assistant"}, {"role": "tool"}, {"role": "assistant"}, {"role": "tool"}]
    rec = session_receipt(local, history)
    assert (rec.unrecorded_model_calls, rec.unrecorded_tool_calls, rec.verdict) == (1, 1, Verdict.UNKNOWN)
    assert session_receipt(local, history[:2]).verdict is Verdict.LOCAL
