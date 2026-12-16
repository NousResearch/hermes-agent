"""`hermes chat -q --max-budget-usd` binds the invocation's own turn, never the session it resumes."""

from types import SimpleNamespace

import pytest

from agent import spend_ceiling
from gateway.session_cli_turn import admit_cli_turn, bind_turn_spend_ceiling, cli_turn_scope
from hermes_cli.cli_init_mixin import _gateway_launch
from hermes_cli.gateway_session_store import _check_resume_launch
from persistence.core.errors import AuthorityRefusal


def _run_admission(agent, admission_id, payload):
    committed = admit_cli_turn(payload).get("cli_turn_v1")
    turn = SimpleNamespace(_ctx=SimpleNamespace(inbound_message_id=admission_id))
    with cli_turn_scope(admission_id, committed):
        bind_turn_spend_ceiling(turn, agent)
    return spend_ceiling.stop_before_call(agent, 0)


def test_ceiling_is_bound_per_admission_and_measured_from_its_start(monkeypatch):
    monkeypatch.setattr("agent.usage_pricing.has_known_pricing", lambda *a, **k: False)
    # A resumed session's cached agent: earlier runs already spent $5 under no ceiling.
    agent = SimpleNamespace(model="m", provider="custom", base_url=None, api_key=None,
                            session_estimated_cost_usd=5.0, session_cost_status="estimated")
    strict = {"text": "x", "spend_ceiling": {"usd": 1.0, "require_pricing": True}}
    assert _run_admission(agent, "a1", strict)[2]["stop"] == "unpriced"  # the new flags bind this run
    assert _run_admission(agent, "a2", {"text": "x"}) is None  # a later plain resume carries none
    # A looser ceiling on this run: the $5 spent before it never counts against it.
    assert _run_admission(agent, "a3", {"text": "x", "spend_ceiling": {"usd": 1.0}}) is None
    agent.session_estimated_cost_usd = 6.5
    assert spend_ceiling.stop_before_call(agent, 2)[2]["estimated_usd"] == pytest.approx(1.5)
    for bad in ({"usd": 0}, {"usd": True}, {"usd": 1, "require_pricing": "yes"}, {"usd": 1, "x": 1}, 3.0):
        with pytest.raises(AuthorityRefusal):
            admit_cli_turn({"spend_ceiling": bad})


def test_resume_with_a_new_ceiling_is_not_refused_by_the_frozen_launch():
    cli = SimpleNamespace(_spend_ceiling=(0.5, True), _resumed=True, model="m")
    frozen = {"info": {"launch_request": {"max_budget_usd": 50.0}}}  # created under a looser ceiling
    _check_resume_launch(_gateway_launch(cli), frozen)
    _check_resume_launch(_gateway_launch(cli), {"info": {"launch_request": {}}})


def test_codex_app_server_turn_is_refused_before_anything_is_sent():
    """The codex app-server makes its own model calls past the loop's per-call gate: a ceiling bound
    to its turn refuses the turn (exit 5) instead of running it unbounded. Other runtimes and turns
    without a ceiling are not refused."""
    from hermes_cli.turn_exit import turn_exit_code
    payload = {"text": "x", "spend_ceiling": {"usd": 0.05}}
    codex = SimpleNamespace(model="gpt-5", api_mode="codex_app_server", session_estimated_cost_usd=0.0)
    committed = admit_cli_turn(payload).get("cli_turn_v1")
    turn = SimpleNamespace(_ctx=SimpleNamespace(inbound_message_id="c1"))
    with cli_turn_scope("c1", committed):
        refusal = bind_turn_spend_ceiling(turn, codex)
    assert refusal["spend_ceiling"]["stop"] == "unenforceable" and refusal["api_calls"] == 0
    assert turn_exit_code(refusal, kanban_worker=False) == spend_ceiling.UNPRICED_EXIT_CODE
    with cli_turn_scope("c2", admit_cli_turn({"text": "x"}).get("cli_turn_v1")):
        assert bind_turn_spend_ceiling(SimpleNamespace(_ctx=SimpleNamespace(inbound_message_id="c2")), codex) is None
    loop = SimpleNamespace(model="m", api_mode="chat_completions", session_estimated_cost_usd=0.0)
    with cli_turn_scope("c3", committed):
        assert bind_turn_spend_ceiling(SimpleNamespace(_ctx=SimpleNamespace(inbound_message_id="c3")), loop) is None


def test_proxied_budgeted_turn_is_refused_before_the_remote_is_called():
    """A proxy-mode gateway forwards turns to a remote Hermes that never receives the ceiling: a
    budgeted admission is refused (exit 5, receipt kept) without a request; a plain one is forwarded."""
    import asyncio
    from gateway.run_turn import GatewayTurnMixin
    from gateway.session_results import execution_result
    from hermes_cli.turn_exit import turn_exit_code
    forwarded = []

    async def via_proxy(**kwargs):
        forwarded.append(kwargs["message"])
        return {"final_response": "remote", "messages": [], "api_calls": 1}

    runner = SimpleNamespace(_get_proxy_url=lambda: "http://127.0.0.1:9", _run_agent_via_proxy=via_proxy)

    def run(admission_id, payload):
        captured = {}
        token = execution_result.set(captured)
        try:
            with cli_turn_scope(admission_id, admit_cli_turn(payload).get("cli_turn_v1")):
                result = asyncio.run(GatewayTurnMixin._run_agent_inner(
                    runner, admission_id, "", [], None, "s1", inbound_message_id=admission_id))
        finally:
            execution_result.reset(token)
        assert captured["result"] is result
        return result

    refused = run("p1", {"text": "x", "spend_ceiling": {"usd": 0.25, "require_pricing": True}})
    assert forwarded == [] and refused["spend_ceiling"]["stop"] == "unenforceable"
    assert turn_exit_code(refused, kanban_worker=False) == spend_ceiling.UNPRICED_EXIT_CODE
    assert run("p2", {"text": "x"})["final_response"] == "remote" and forwarded == ["p2"]
