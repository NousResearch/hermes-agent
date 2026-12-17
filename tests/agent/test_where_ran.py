"""Contracts for ``agent/where_ran.py``: the "where this session ran" receipt never claims more than was
observed, and a failed attempt is visible without an invented charge."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st

from agent.where_ran import (
    Place, Verdict, endpoint_place, link_child, note_model_call, note_tool_call, note_unseen_failure, receipt, receipt_lines, session_receipt,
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


@pytest.mark.parametrize(("base_url", "place"), [
    ("https://10.1.example.com/v1", Place.CLOUD),  # a public DNS name, not an address in 10.0.0.0/8
    ("https://192.168.example.com/v1", Place.CLOUD),
    ("http://10.1.2.3:8000/v1", Place.NETWORK),
    ("http://100.101.102.103/v1", Place.NETWORK),  # tailnet (CGNAT)
    ("http://[fd00::1]:8080/v1", Place.NETWORK),
    ("http://169.254.1.2/v1", Place.NETWORK),
    ("http://127.0.0.2:11434/v1", Place.DEVICE),
    ("http://[::1]:11434/v1", Place.DEVICE),
    ("http://[::ffff:127.0.0.1]/v1", Place.DEVICE),
    ("http://localhost:11434/v1", Place.DEVICE),
    ("http://0.0.0.0:8000/v1", Place.DEVICE),
    ("https://8.8.8.8/v1", Place.CLOUD),
    ("http://ollama:11434/v1", Place.UNKNOWN),  # names whose address was never seen are not placed
    ("http://gpu-box.local:8000/v1", Place.UNKNOWN),
    ("http://host.docker.internal:11434/v1", Place.UNKNOWN),
    ("", Place.UNKNOWN),
])
def test_endpoint_place_comes_from_the_parsed_address_not_a_hostname_pattern(base_url, place):
    assert endpoint_place(base_url) is place


def test_local_receipt_states_the_destination_without_ownership_or_upstream_claims():
    sid = _sid()
    note_model_call(sid, kind="planner", model="m", base_url=_ENDPOINTS["network"], ok=True)
    note_model_call(sid, kind="auxiliary", task="title", model="m", base_url=_ENDPOINTS["device"], ok=True)
    text = "\n".join(receipt_lines(receipt(sid))).lower()
    assert "private network" in text and "this computer" in text
    assert "your network" not in text and "your machines" not in text and "stayed" not in text
    assert "forward" in text  # a local server or proxy may pass requests on; the receipt says so


def test_observed_internal_tools_and_nested_web_calls_do_not_distort_transcript_coverage():
    from agent.tool_executor import _ToolCallRef, _emit_tool_complete_and_risk

    sid = _sid()
    agent = SimpleNamespace(session_id=sid, tool_complete_callback=None)
    for name in ("process_manage", "todo_list", "memory", "delegate_task"):
        ref = _ToolCallRef(name, {"device": "user"}, sid, _sid(), [])
        _emit_tool_complete_and_risk(agent, ref, "ok", None, False)
    observed = receipt(sid, transcript_tool_calls=4)
    assert observed.verdict is Verdict.LOCAL and observed.unrecorded_tool_calls == 0
    note_tool_call(sid, "web_search", nested=True)
    after = receipt(sid, transcript_tool_calls=5)
    assert after.verdict is Verdict.CLOUD and after.unrecorded_tool_calls == 1


def test_browser_location_requires_a_route_not_a_tool_prefix():
    from agent.where_ran import note_browser_route, note_tool_place
    from approval.context import reset_current_observability_context, set_current_observability_context

    sid = _sid()
    agent = SimpleNamespace(session_id=sid)
    for backend in ("local", "cloud"):
        tokens = set_current_observability_context(session_id=sid, tool_call_id=backend)
        try:
            note_browser_route(backend)
        finally:
            reset_current_observability_context(tokens)
    note_tool_place(agent, "browser_exec", {}, sid, "local")
    assert receipt(sid).verdict is Verdict.LOCAL
    note_tool_place(agent, "browser_exec", {}, sid, "unresolved")
    assert receipt(sid).verdict is Verdict.UNKNOWN
    note_tool_place(agent, "browser_exec", {}, sid, "cloud")
    assert receipt(sid).verdict is Verdict.CLOUD


def test_same_session_id_in_another_profile_cannot_read_or_extend_the_receipt(tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    sid, child = _sid(), _sid()
    link_child(sid, child)
    note_model_call(child, kind="planner", model="private", base_url=_ENDPOINTS["cloud"], ok=True)
    before = receipt(sid)
    token = set_hermes_home_override(tmp_path / "other")
    try:
        assert receipt(sid).verdict is Verdict.NOTHING
        note_tool_call(sid, "terminal", "local")
        link_child(sid, child)
        assert receipt(sid).verdict is Verdict.UNKNOWN
    finally:
        reset_hermes_home_override(token)
    assert receipt(sid) == before


def test_child_tool_retains_its_kind_and_eviction_cannot_make_parent_local(monkeypatch):
    from agent import where_ran

    monkeypatch.setattr(where_ran, "_ledgers", where_ran.OrderedDict())
    monkeypatch.setattr(where_ran, "_MAX_SESSIONS", 2)
    sid, child = _sid(), _sid()
    note_tool_call(child, "web_search")
    link_child(sid, child)
    note_tool_call(sid, "terminal", "local")
    assert receipt(sid).steps[-1].kind == "web"
    note_tool_call(_sid(), "terminal", "local")
    assert receipt(sid).verdict is Verdict.UNKNOWN


def _charge_text(calls: list[tuple]) -> str:
    sid = _sid()
    for cost, status in calls:
        note_model_call(sid, kind="planner", model="m", base_url=_ENDPOINTS["cloud"], ok=True, cost_usd=cost,
                        cost_status=status)
    return receipt_lines(receipt(sid))[2]


def test_charge_keeps_tiny_known_zero_included_and_unpriced_calls_apart():
    """A positive amount never reads as zero, a known $0 is a price, and unpriced calls never hide in an estimate."""
    assert "~$<0.0001 estimated" in _charge_text([(0.000001, "estimated")])
    assert "$0.00 estimated" in _charge_text([(0.0, "actual")]) and "unknown" not in _charge_text([(0.0, "actual")])
    assert _charge_text([(None, "included")]).endswith("included in plan")
    assert _charge_text([(None, "unknown"), (None, None)]).endswith("price unknown")
    for bad in (float("nan"), float("inf"), -1.0, True, "0.5"):  # never summed: the call stays unpriced
        assert _charge_text([(bad, "estimated")]).endswith("price unknown")
    mixed = _charge_text([(0.25, "estimated"), (None, "unknown"), (None, "included")])
    assert mixed.endswith("~$0.25 estimated, included in plan, 1 call(s) unpriced")


def test_worker_round_trip_preserves_pricing_and_rejects_invalid_numbers():
    import math
    from agent.where_ran import export_observations, merge_observations

    worker = _sid()
    for cost, status in [(0.0, "actual"), (None, "unknown"), (None, "included")]:
        note_model_call(worker, kind="planner", model="m", base_url=_ENDPOINTS["cloud"], ok=True, cost_usd=cost,
                        cost_status=status)
    payload = export_observations([worker])
    owner = _sid()
    assert merge_observations(owner, payload)
    (step,) = receipt(owner).steps
    assert (step.calls, step.priced, step.included, step.cost_usd) == (3, 1, 1, 0.0)
    assert receipt_lines(receipt(owner))[2] == receipt_lines(receipt(worker))[2]

    (good,) = payload["steps"]
    for bad in ({"cost_usd": math.nan}, {"cost_usd": math.inf}, {"cost_usd": -0.5}, {"cost_usd": True},
                {"priced": 3}, {"included": False}, {"cost_usd": 0.5, "priced": 0}):
        assert not merge_observations(_sid(), payload | {"steps": [good | bad]}), bad


@pytest.mark.parametrize("late_cloud", [True, False])
def test_worker_snapshot_past_the_row_cap_keeps_totals_and_never_reads_local(late_cloud):
    """More destinations than the wire carries: repeat destinations (subagents on one model) merge first, the rest
    fold without losing calls, retries or cost, a late cloud call still reads as cloud, and an all-local
    session whose rows were folded is no longer claimed local-only."""
    from agent.where_ran import _WIRE_MAX_STEPS, export_observations, merge_observations

    worker = _sid()
    for _ in range(200):  # 200 subagents on one local model: one destination, one row
        kid = _sid()
        link_child(worker, kid)
        note_model_call(kid, kind="planner", model="c", base_url=_ENDPOINTS["device"], ok=True)
    assert len(export_observations([worker])["steps"]) == 1
    for i in range(_WIRE_MAX_STEPS + 40):
        note_model_call(worker, kind="auxiliary", task=f"t{i}", model="a", base_url=_ENDPOINTS["device"], ok=False)
        note_model_call(worker, kind="auxiliary", task=f"t{i}", model="a", base_url=_ENDPOINTS["device"], ok=True,
                        cost_usd=0.01, cost_status="estimated")
    if late_cloud:
        note_model_call(worker, kind="auxiliary", task="late", model="a", base_url=_ENDPOINTS["cloud"], ok=True,
                        cost_usd=0.5, cost_status="estimated")
    payload = export_observations([worker])
    assert len(payload["steps"]) <= _WIRE_MAX_STEPS
    owner = _sid()
    assert merge_observations(owner, payload)
    sent, got = receipt(worker).steps, receipt(owner).steps
    for attr in ("calls", "failed", "priced"):
        assert sum(getattr(s, attr) for s in got) == sum(getattr(s, attr) for s in sent), attr
    assert round(sum(s.cost_usd for s in got), 6) == round(sum(s.cost_usd for s in sent), 6)
    assert receipt(owner).verdict is (Verdict.CLOUD if late_cloud else Verdict.UNKNOWN)
    assert receipt(worker).verdict is (Verdict.CLOUD if late_cloud else Verdict.LOCAL)
