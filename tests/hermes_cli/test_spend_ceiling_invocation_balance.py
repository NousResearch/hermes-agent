"""One `hermes chat -q --max-budget-usd` invocation shares ONE balance across all its turns.

Follow-ups inside the invocation (a handed-back /steer, a quiet notify completion, a Kanban goal
turn) each submit their own admission. Each used to resend the full ceiling, and the owner re-based
spend at that admission's start, so a $0.05 run could spend $0.04 on every turn forever. The client
(``GatewayAgent``) now carries the invocation's running total from each turn's result into the next
submit; a separate invocation (a resume) still starts from zero.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent import spend_ceiling
from gateway.session_cli_turn import admit_cli_turn, bind_turn_spend_ceiling, cli_turn_scope
from hermes_cli.gateway_agent import GatewayAgent


def _client(ceiling, strict=False):
    """A one-shot thin client as ``_run_quiet_single_query`` binds it (one per invocation)."""
    client = object.__new__(GatewayAgent)
    client.__dict__.update(_session_id="s-1", _voice_turn_pending=False, _client_surface_pending=None,
                           _pending_cli_user_message=None, _finite=True, clarify_callback=None,
                           _turn_route=None, _turn_reasoning=None, _moa_preset=None)
    client._state = lambda: SimpleNamespace(info={})
    spend_ceiling.bind(client, ceiling, strict)
    return client


def _turn(client, owner, n, cost, status="estimated"):
    """One admission on the owner's cached agent: submit, admit, bind, gate, one priced call, settle."""
    committed = admit_cli_turn(client._submit_params(f"turn {n}", None, None)).get("cli_turn_v1")
    turn = SimpleNamespace(_ctx=SimpleNamespace(inbound_message_id=f"a{n}"))
    with cli_turn_scope(f"a{n}", committed):
        bind_turn_spend_ceiling(turn, owner)
    stop = spend_ceiling.stop_before_call(owner, 0)
    if stop is not None:
        result = {"completed": False, "api_calls": 0, "spend_ceiling": stop[2]}
    else:
        owner.session_estimated_cost_usd += cost
        owner.session_api_calls += 1
        owner.session_cost_status = status
        result = {"completed": True, "api_calls": 1, "spend_ceiling": spend_ceiling.tally(owner, 1)}
    getattr(client, "_tally_spend", lambda _r: None)(result)  # absent on base: the behavioural red
    return result


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setattr("agent.usage_pricing.has_known_pricing", lambda *a, **k: True)
    # The gateway's cached agent for the session: $5 already spent by earlier, unrelated runs.
    return SimpleNamespace(model="m", provider="custom", base_url=None, api_key=None, api_mode="chat_completions",
                           session_estimated_cost_usd=5.0, session_api_calls=7, session_cost_status="estimated")


def test_follow_up_turns_share_the_invocation_balance_and_a_resume_starts_fresh(owner):
    client = _client(0.05)
    first = _turn(client, owner, 1, 0.04)
    second = _turn(client, owner, 2, 0.04)  # $0.04 < $0.05 left on entry: its one call is made
    third = _turn(client, owner, 3, 0.04)
    assert not first["spend_ceiling"].get("stop") and not second["spend_ceiling"].get("stop")
    assert second["spend_ceiling"]["estimated_usd"] == pytest.approx(0.08)  # the invocation's total
    assert third["spend_ceiling"]["stop"] == "ceiling", "a follow-up got a fresh budget"
    assert third["api_calls"] == 0 and spend_ceiling.exit_code_for(third) == spend_ceiling.SPEND_CEILING_EXIT_CODE
    # A separate invocation resuming the same session (same cached agent) gets its own budget.
    assert not _turn(_client(0.05), owner, 4, 0.01)["spend_ceiling"].get("stop")


def test_strict_run_refuses_a_follow_up_after_an_unmetered_turn_including_in_managed_workers(owner, tmp_path, monkeypatch):
    client = _client(0.05, strict=True)
    _turn(client, owner, 1, 0.0, status="unknown")  # answered, but its response could not be priced
    refused = _turn(client, owner, 2, 0.01)
    assert refused["spend_ceiling"]["stop"] == "unpriced" and refused["spend_ceiling"]["cause"] == "response_unmetered"
    # A turn that answered with no tally at all (adopted, or its worker died) is unmetered too.
    lost = _client(0.05, strict=True)
    lost._tally_spend({"completed": True, "api_calls": 2})
    assert lost._submit_params("x", None, None)["spend_ceiling"]["unmetered"] is True
    # A managed worker builds a fresh agent per turn: the carried balance binds it the same way.
    from agent import managed_worker as worker
    carried = admit_cli_turn({"text": "x", "spend_ceiling": {"usd": 0.05, "spent_usd": 0.06}})["cli_turn_v1"]
    frame = {"policy": {"request_json": json.dumps({"spend_ceiling_v1": carried["spend_ceiling"]})}}
    monkeypatch.setattr("gateway.session_worker_construct.worker_route", lambda *_: {})
    fresh = worker._construct_agent(frame, SimpleNamespace, None, model="m", provider="custom", base_url=None,
                                    api_key=None, session_estimated_cost_usd=0.0, session_cost_status="unknown")
    assert spend_ceiling.stop_before_call(fresh, 0)[2]["estimated_usd"] == pytest.approx(0.06)
    for bad in ({"usd": 1, "spent_usd": -1}, {"usd": 1, "spent_usd": True}, {"usd": 1, "unmetered": 1}):
        with pytest.raises(Exception):
            admit_cli_turn({"spend_ceiling": bad})

def test_strict_run_refuses_a_follow_up_after_a_turn_whose_worker_left_no_result(owner):
    """A lost managed worker settles its admission ``unknown`` with no stored result: the receipt the
    client reads has none, and the result defaults (``api_calls: 0``) are not a report of no spend."""
    from hermes_cli.gateway_agent import _Turn
    client = _client(0.05, strict=True)
    client.connection = SimpleNamespace(call=lambda verb, **_kw: {"status": "unknown"} if verb == "prompt.receipt" else None)
    client._apply_usage = lambda *_a: None  # session.stats refresh: a separate read, not under test
    turn = client._turn = _Turn("s-1")
    turn.admission = "a1"
    client._result([], "go", {"status": "error", "text": "Worker execution is unknown."}, turn)
    carried = admit_cli_turn(client._submit_params("next", None, None))["cli_turn_v1"]
    with cli_turn_scope("a2", carried):
        bind_turn_spend_ceiling(SimpleNamespace(_ctx=SimpleNamespace(inbound_message_id="a2")), owner)
    refused = spend_ceiling.stop_before_call(owner, 0)
    assert refused and refused[2]["cause"] == "response_unmetered", "a lost worker's spend read as zero"


def test_final_receipt_carries_the_gateway_settled_completion_spend():
    """A completion of work this run started ran (and was charged) in the gateway after the client's last
    turn: the one-shot's final receipt reports the gateway's settled balance, not only its own turns."""
    from hermes_cli.cli_single_query import _settled_spend_result
    client = _client(1.0)
    client.__dict__["_invocation_spend"] = spend_ceiling.InvocationSpend()
    settled = {"spent_usd": 0.4, "unmetered": False}
    client.session_id = "s-1"
    client.connection = SimpleNamespace(call=lambda *a, **k: {"api_calls": 3, "invocation_spend": settled})
    client._state = lambda: SimpleNamespace(info={}, apply_usage=lambda _s: None)
    own = {"completed": True, "api_calls": 1, "spend_ceiling": {"ceiling_usd": 1.0, "estimated_usd": 0.1,
                                                                "model_calls": 1, "cost_status": "estimated"}}
    client._tally_spend(own)
    cli = SimpleNamespace(agent=client)
    assert _settled_spend_result(cli, own)["spend_ceiling"]["estimated_usd"] == pytest.approx(0.4)
    assert _settled_spend_result(cli, own)["spend_ceiling"]["estimated_usd"] == pytest.approx(0.4), "idempotent"
    assert client._invocation_spend.spent_usd == pytest.approx(0.4) and not own["spend_ceiling"].get("stop")
    settled.update(spent_usd=1.05)  # the gateway stopped a completion at the limit
    stopped = _settled_spend_result(cli, own)
    assert stopped["spend_ceiling"]["stop"] == "ceiling"
    assert spend_ceiling.exit_code_for(stopped) == spend_ceiling.SPEND_CEILING_EXIT_CODE
    plain = _client(None)
    plain.connection = client.connection
    plain._state = client._state
    assert _settled_spend_result(SimpleNamespace(agent=plain), {"final_response": "x"}) == {"final_response": "x"}


@pytest.mark.parametrize("strict", [True, False])
def test_final_receipt_carries_a_strict_stop_from_an_unmetered_attached_completion(strict):
    """A completion this run started went unmetered in the gateway (no usage) while the known total stays
    under the limit: a ``--require-pricing`` run's final receipt is a pricing stop (exit 5), never a
    success; without ``--require-pricing`` the total is only marked a lower bound."""
    from hermes_cli.cli_single_query import _settled_spend_result, _single_query_exit_code
    client = _client(1.0, strict=strict)
    client.__dict__["_invocation_spend"] = spend_ceiling.InvocationSpend()
    client.session_id = "s-1"
    settled = {"spent_usd": 0.1, "unmetered": True}
    client.connection = SimpleNamespace(call=lambda *a, **k: {"api_calls": 2, "invocation_spend": settled})
    client._state = lambda: SimpleNamespace(info={}, apply_usage=lambda _s: None)
    own = {"completed": True, "api_calls": 1, "spend_ceiling": {"ceiling_usd": 1.0, "estimated_usd": 0.1,
                                                                "model_calls": 1, "cost_status": "estimated"}}
    client._tally_spend(own)
    final = _settled_spend_result(SimpleNamespace(agent=client), own)
    assert final["spend_ceiling"]["cost_status"] == "unknown"
    if strict:
        assert final["spend_ceiling"]["stop"] == "unpriced"
        assert final["spend_ceiling"]["cause"] == "response_unmetered"
        assert _single_query_exit_code(final) == spend_ceiling.UNPRICED_EXIT_CODE
    else:
        assert not final["spend_ceiling"].get("stop") and _single_query_exit_code(final) == 0


def test_abandoned_in_flight_subagent_stops_every_follow_up_on_any_budget(owner):
    """A turn of a (non-strict) budgeted run abandoned a subagent still in flight: its spend has no known
    amount. Every later turn of the SAME invocation (a follow-up, a replacement client) is refused before
    its first call with ``child_unresolved``; a separate invocation on the same cached agent is not, and
    an ordinary unpriced response in a non-strict run still continues."""
    from hermes_cli.cli_single_query import _settled_spend_result, _single_query_exit_code
    cli = SimpleNamespace(_spend_ceiling=(1.0, False))
    client = _client(None)
    spend_ceiling.bind_client(cli, client)
    assert not _turn(client, owner, 1, 0.0, status="unknown")["spend_ceiling"].get("stop"), "plain unknown usage continues"
    committed = admit_cli_turn(client._submit_params("turn 2", None, None))["cli_turn_v1"]
    with cli_turn_scope("a2", committed):
        bind_turn_spend_ceiling(SimpleNamespace(_ctx=SimpleNamespace(inbound_message_id="a2")), owner)
    owner.subagent_spend_unresolved = True  # the turn timed out a child that is still running
    abandoned = {"completed": True, "api_calls": 1, "spend_ceiling": spend_ceiling.tally(owner, 1)}
    client._tally_spend(abandoned)
    refused = _turn(client, owner, 3, 0.01)
    assert refused["api_calls"] == 0 and refused["spend_ceiling"]["cause"] == "child_unresolved"
    assert refused["spend_ceiling"]["spend_unresolved"] is True and refused["spend_ceiling"]["stop"] == "unpriced"
    replacement = _client(None)  # a reconnect rebuilds the client from the invocation's balance
    spend_ceiling.bind_client(cli, replacement)
    assert _turn(replacement, owner, 4, 0.01)["spend_ceiling"]["cause"] == "child_unresolved"
    # The one-shot's final receipt: a pricing stop (exit 5) even without --require-pricing.
    client.session_id = "s-1"
    client.connection = SimpleNamespace(call=lambda *a, **k: {"api_calls": 2})
    client._state = lambda: SimpleNamespace(info={}, apply_usage=lambda _s: None)
    final = _settled_spend_result(SimpleNamespace(agent=client), abandoned)
    assert final["spend_ceiling"]["cause"] == "child_unresolved"
    assert _single_query_exit_code(final) == spend_ceiling.UNPRICED_EXIT_CODE
    # Another invocation resuming the session on the same cached agent never inherits it.
    assert not _turn(_client(1.0), owner, 5, 0.01)["spend_ceiling"].get("stop")
