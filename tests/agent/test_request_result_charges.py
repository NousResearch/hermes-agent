"""Request-level charge attribution: a tool result is charged only to the requests that actually carried it.

The requests are the real messages a session would send; the result is cleared from context by the
compressor's own placeholder, and each request is recorded through the store's real accounting queue
before ``InsightsEngine`` reads the report back from the same ``state.db``.
"""

from __future__ import annotations

import json
import pytest

from agent.context_compressor import _PRUNED_TOOL_PLACEHOLDER
from agent.insights import InsightsEngine
from agent.request_ledger import request_record
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

BIG = "x" * 40_000


def _call(call_id: str, tool: str, **arguments) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": tool, "arguments": json.dumps(arguments)}}


def _tool(call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _opt_in(home, on: bool) -> None:
    (home / "config.yaml").write_text(f"privacy:\n  local_request_attribution: {str(on).lower()}\n", encoding="utf-8")


@pytest.fixture()
def store(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


@pytest.fixture()
def opted_in(tmp_path):
    """This profile's own config.yaml opts in, read through the scoped home a multiplexed call runs under."""
    _opt_in(tmp_path, True)
    token = set_hermes_home_override(tmp_path)
    yield
    reset_hermes_home_override(token)


def test_attribution_is_off_by_default_per_profile_and_turning_it_off_keeps_earlier_rows(store, tmp_path):
    on_home, off_home = tmp_path / "on", tmp_path / "off"
    for home in (on_home, off_home):
        home.mkdir()
    _opt_in(on_home, True)
    (off_home / "config.yaml").write_text("privacy:\n  local_request_attribution: 'true'\n", encoding="utf-8")  # a string is no opt-in
    seed_session(store, session_id="s1", source="cli", model="m-a")
    messages = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [_call("c-1", "web_extract", urls=["u"])]},
                _tool("c-1", BIG)]

    def record(home) -> object:
        token = set_hermes_home_override(home) if home else None
        try:
            return request_record(messages)
        finally:
            if token is not None:
                reset_hermes_home_override(token)

    assert record(None).results == () and record(off_home).results == ()  # default off; another profile's opt-in never leaks in
    on = record(on_home)
    assert [r.tool_name for r in on.results] == ["web_extract"]
    for request in (on, record(on_home)):  # two attributed requests, then the owner turns it off
        store.usage.queue_usage("s1", UsageDelta(tokens=TokenCounts(input_tokens=10), api_call_count=1, estimated_cost_usd=1.0,
                                                 route=BillingRoute("m-a", "p-1"), request=request))
    _opt_in(on_home, False)
    off = record(on_home)
    assert off.results == ()
    store.usage.queue_usage("s1", UsageDelta(tokens=TokenCounts(input_tokens=10), api_call_count=1, estimated_cost_usd=1.0,
                                             route=BillingRoute("m-a", "p-1"), request=off))
    assert store.usage.flush_usage()

    token = set_hermes_home_override(on_home)
    try:
        rc = InsightsEngine(None, persistence=store).generate(days=1)["result_charges"]
    finally:
        reset_hermes_home_override(token)
    # The un-attributed request still counts toward usage; the two earlier attributed ones keep their charge.
    assert (rc["requests"], rc["charge"], rc["requests_with_results"]) == (3, 3.0, 2)
    assert rc["attribution_enabled"] is False


def test_a_cleared_result_is_charged_to_the_two_requests_that_carried_it_and_shares_never_add_up_to_a_second_bill(store, opted_in):
    seed_session(store, session_id="s1", source="cli", model="m-a")
    messages: list[dict] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"},
                            {"role": "assistant", "content": "", "tool_calls": [_call("c-big", "web_extract", urls=["u"])]},
                            _tool("c-big", BIG)]
    charges = iter((1.0, 2.0, 4.0, 8.0, 16.0))

    def send() -> None:
        store.usage.queue_usage("s1", UsageDelta(
            tokens=TokenCounts(input_tokens=1000), api_call_count=1, estimated_cost_usd=next(charges),
            route=BillingRoute("m-a", "p-1"), request=request_record([dict(m) for m in messages])))

    send()  # 1: carries the large result
    messages += [{"role": "assistant", "content": "", "tool_calls": [
        _call("c-skill", "skill_view", name="research"),
        _call("c-app", "tool_call", calls=[{"name": "connectors__github__search_issues", "arguments": {}}])]},
        _tool("c-skill", "skill body " * 50), _tool("c-app", "issues " * 50)]
    send()  # 2: the large result, a skill and a connector result
    messages[3] = {**messages[3], "content": _PRUNED_TOOL_PLACEHOLDER}  # the compressor clears the large result
    send()  # 3: skill + connector only
    del messages[3:]  # a compaction summarises everything after the user turn away
    messages.append({"role": "assistant", "content": "summary of earlier work"})
    send()  # 4
    send()  # 5
    assert store.usage.flush_usage()

    rc = InsightsEngine(None, persistence=store).generate(days=1)["result_charges"]

    # Only the two requests that carried the large result are charged to it.
    (web,) = [r for r in rc["dimensions"]["tool"] if r["name"] == "web_extract"]
    assert (web["requests"], web["shared_charge"], web["sole_charge"]) == (2, 3.0, 1.0)
    assert (rc["requests"], rc["charge"]) == (5, 31.0)
    # Requests 1-3 carried any result; that is the only total, and it is billed once.
    assert (rc["requests_with_results"], rc["charge_with_results"]) == (3, 7.0)
    (skill,) = rc["dimensions"]["skill"]
    (connector,) = rc["dimensions"]["connector"]
    assert (skill["name"], skill["requests"], skill["shared_charge"]) == ("research", 2, 6.0)
    assert (connector["name"], connector["requests"], connector["shared_charge"]) == ("github", 2, 6.0)
    # The skill and connector shares overlap (both carried by requests 2-3): added together they exceed
    # the real total, and the report's own total stays the one bill.
    assert skill["shared_charge"] + connector["shared_charge"] > rc["charge_with_results"]
    for dim in ("tool", "skill", "connector"):
        assert sum(r["sole_charge"] for r in rc["dimensions"][dim]) <= rc["charge_with_results"]
    # Identifiers only: no result content reached the ledger.
    from tests.fixtures.storage_holder import raw_holder
    rows = raw_holder(store)._read_all("SELECT * FROM request_result_spans")
    assert rows and not any("xxxx" in str(tuple(r)) or "skill body" in str(tuple(r)) for r in rows)
