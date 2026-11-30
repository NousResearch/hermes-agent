"""Interactive sessions pause at a configured estimated-spend checkpoint."""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from agent import spend_pause
from agent.turn_iteration_prep import begin_iteration


def _agent(cost: str) -> SimpleNamespace:
    return SimpleNamespace(
        session_estimated_cost_usd=Decimal(cost),
        _spend_pause_approved_through_usd=Decimal(0),
    )


def _config(ceiling: str = "20") -> dict:
    return {"agent": {"interactive_spend_ceiling_usd": ceiling}}


def test_below_ceiling_does_not_request_approval(monkeypatch):
    monkeypatch.setattr(spend_pause, "load_config", lambda: _config())
    monkeypatch.setattr(spend_pause, "_has_approval_surface", lambda: True)
    monkeypatch.setattr(
        spend_pause,
        "request_tool_approval",
        lambda *args, **kwargs: pytest.fail("approval requested below the ceiling"),
    )

    decision = spend_pause.authorize_spend(_agent("19.99"))

    assert decision.allowed is True


@pytest.mark.parametrize(
    ("recorded_spend", "expected_new_ceiling"),
    [("20.00", Decimal(40)), ("45.00", Decimal(60))],
)
def test_at_or_above_ceiling_resumes_only_after_recorded_operator_approval(
    monkeypatch, recorded_spend, expected_new_ceiling
):
    monkeypatch.setattr(spend_pause, "load_config", lambda: _config())
    monkeypatch.setattr(spend_pause, "_has_approval_surface", lambda: True)
    requests = []

    def approve(tool_name, reason, *, rule_key, approval_callback=None):
        requests.append({"tool": tool_name, "reason": reason, "rule": rule_key})
        return {"approved": True, "user_approved": True}

    monkeypatch.setattr(spend_pause, "request_tool_approval", approve)
    agent = _agent(recorded_spend)

    decision = spend_pause.authorize_spend(agent)

    assert decision.allowed is True
    assert agent._spend_pause_approved_through_usd == expected_new_ceiling
    assert len(requests) == 1
    assert f"${recorded_spend}" in requests[0]["reason"]


def test_unrecorded_or_denied_approval_does_not_resume(monkeypatch):
    monkeypatch.setattr(spend_pause, "load_config", lambda: _config())
    monkeypatch.setattr(spend_pause, "_has_approval_surface", lambda: True)
    monkeypatch.setattr(
        spend_pause, "request_tool_approval",
        lambda *args, **kwargs: {"approved": True},
    )

    decision = spend_pause.authorize_spend(_agent("20.00"))

    assert decision.allowed is False
    assert "operator approval" in decision.message


def test_ceiling_is_read_from_the_real_config_loader(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert spend_pause.configured_spend_ceiling() == Decimal("20.0")

    (tmp_path / "config.yaml").write_text(
        "agent:\n  interactive_spend_ceiling_usd: 7.50\n", encoding="utf-8"
    )

    assert spend_pause.configured_spend_ceiling() == Decimal("7.50")


def test_iteration_denial_stops_before_incrementing_the_billable_call_count(monkeypatch):
    monkeypatch.setattr(
        spend_pause,
        "authorize_spend",
        lambda agent: spend_pause.SpendPauseDecision(False, "Paused pending operator approval."),
    )
    agent = SimpleNamespace(
        _drain_pending_redirect=lambda: None,
        _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None),
        _interrupt_requested=False,
        _touch_activity=lambda message: None,
        _budget_grace_call=False,
        iteration_budget=SimpleNamespace(consume=lambda: True),
        quiet_mode=True,
        _api_call_count=0,
    )
    import sys
    from types import ModuleType
    loop = ModuleType("agent.conversation_loop")
    loop._apply_active_turn_redirect = lambda *args: None
    loop._review_input_budget_exhausted = lambda agent: False
    monkeypatch.setitem(sys.modules, "agent.conversation_loop", loop)

    result = begin_iteration(
        agent,
        messages=[], conversation_history=[], original_user_message="continue",
        api_call_count=0, interrupted=False, _turn_exit_reason="unknown",
    )

    assert result.action == "break"
    assert result.api_call_count == 0
    assert result.final_response == "Paused pending operator approval."
    assert result._turn_exit_reason == "interactive_spend_pause"


# ── local and oneshot hard gate ───────────────────────────────────────────────

def _gate_agent(cost: str, *, platform: str = "cli") -> SimpleNamespace:
    return SimpleNamespace(
        session_estimated_cost_usd=Decimal(cost),
        _spend_pause_approved_through_usd=Decimal(0),
        platform=platform,
    )


def _pin_policy(monkeypatch, source):
    monkeypatch.setattr(spend_pause, "_active_local_policy", lambda: SimpleNamespace(source=source))


def _pin_config(monkeypatch, **agent_settings):
    monkeypatch.setattr(spend_pause, "load_config", lambda: {"agent": agent_settings})


def test_gate_source_is_the_stored_label(monkeypatch):
    for label in ("cli", "tui", "gui", "acp", "local"):
        _pin_policy(monkeypatch, label)
        assert spend_pause.session_spend_source(_gate_agent("0")) == "local"
    for label in ("oneshot", "cron", "kanban", "tool"):
        _pin_policy(monkeypatch, label)
        assert spend_pause.session_spend_source(_gate_agent("0")) == label
    monkeypatch.setattr(spend_pause, "_active_local_policy", lambda: None)
    from agent import session_source as session_source_module
    monkeypatch.setattr(session_source_module, "session_source_for", lambda platform: "cli")
    assert spend_pause.session_spend_source(_gate_agent("0")) == "cli"


def test_local_session_below_ceiling_continues(monkeypatch):
    _pin_policy(monkeypatch, "gui")
    _pin_config(monkeypatch, session_spend_ceiling_usd="5")
    monkeypatch.setattr(spend_pause, "_has_approval_surface", lambda: True)
    monkeypatch.setattr(
        spend_pause, "request_tool_approval",
        lambda *args, **kwargs: pytest.fail("the local gate must not ask for approval"),
    )

    assert spend_pause.authorize_spend(_gate_agent("4.99")).allowed is True


@pytest.mark.parametrize("recorded_spend", ["5.00", "5.01", "7.50"])
def test_local_session_at_or_above_ceiling_halts_before_the_call(monkeypatch, recorded_spend):
    _pin_policy(monkeypatch, "gui")
    _pin_config(monkeypatch, session_spend_ceiling_usd="5")

    decision = spend_pause.authorize_spend(_gate_agent(recorded_spend))

    assert decision.allowed is False
    assert decision.turn_exit_reason == "session_spend_gate"
    assert decision.failed is True
    assert f"${recorded_spend}" in decision.message
    assert "$5.00" in decision.message
    assert "local session" in decision.message
    assert "agent.session_spend_ceiling_usd" in decision.message


def test_oneshot_session_below_ceiling_continues(monkeypatch):
    _pin_policy(monkeypatch, "oneshot")
    _pin_config(monkeypatch, session_spend_ceiling_usd="5")

    assert spend_pause.authorize_spend(_gate_agent("4.99")).allowed is True


def test_oneshot_session_at_ceiling_halts(monkeypatch):
    _pin_policy(monkeypatch, "oneshot")
    _pin_config(monkeypatch, session_spend_ceiling_usd="5")

    decision = spend_pause.authorize_spend(_gate_agent("5.00"))

    assert decision.allowed is False
    assert decision.turn_exit_reason == "session_spend_gate"
    assert "oneshot session" in decision.message


@pytest.mark.parametrize("ceiling", ["0", "0.0", None])
@pytest.mark.parametrize("policy_source", ["gui", "oneshot"])
def test_zero_or_null_ceiling_disables_the_gate(monkeypatch, ceiling, policy_source):
    _pin_policy(monkeypatch, policy_source)
    _pin_config(monkeypatch, session_spend_ceiling_usd=ceiling)
    monkeypatch.setattr(
        spend_pause, "request_tool_approval",
        lambda *args, **kwargs: pytest.fail("a disabled gate must not ask for approval"),
    )

    assert spend_pause.authorize_spend(_gate_agent("100.00")).allowed is True


def test_classic_oneshot_marker_is_gated(monkeypatch):
    """A -q/-Q run outside the gateway carries the single-query marker, not a policy."""
    monkeypatch.setattr(spend_pause, "_active_local_policy", lambda: None)
    from agent import session_source as session_source_module
    monkeypatch.setattr(session_source_module, "session_source_for", lambda platform: "oneshot")
    _pin_config(monkeypatch, session_spend_ceiling_usd="5")

    assert spend_pause.authorize_spend(_gate_agent("5.00")).allowed is False


def test_cron_session_keeps_its_own_budget(monkeypatch):
    _pin_policy(monkeypatch, "cron")
    _pin_config(monkeypatch, session_spend_ceiling_usd="5", interactive_spend_ceiling_usd=None)
    monkeypatch.setattr(spend_pause, "_has_approval_surface", lambda: False)

    assert spend_pause.authorize_spend(_gate_agent("100.00")).allowed is True


def test_interactive_session_is_not_halted_by_the_local_ceiling(monkeypatch):
    monkeypatch.setattr(spend_pause, "_active_local_policy", lambda: None)
    from agent import session_source as session_source_module
    monkeypatch.setattr(session_source_module, "session_source_for", lambda platform: "cli")
    _pin_config(monkeypatch, session_spend_ceiling_usd="5", interactive_spend_ceiling_usd="20")
    monkeypatch.setattr(spend_pause, "_has_approval_surface", lambda: True)
    monkeypatch.setattr(
        spend_pause, "request_tool_approval",
        lambda *args, **kwargs: pytest.fail("below the interactive ceiling the operator is not asked"),
    )

    assert spend_pause.authorize_spend(_gate_agent("10.00")).allowed is True


def test_interactive_session_still_asks_at_the_interactive_ceiling(monkeypatch):
    monkeypatch.setattr(spend_pause, "_active_local_policy", lambda: None)
    from agent import session_source as session_source_module
    monkeypatch.setattr(session_source_module, "session_source_for", lambda platform: "cli")
    _pin_config(monkeypatch, session_spend_ceiling_usd="5", interactive_spend_ceiling_usd="20")
    monkeypatch.setattr(spend_pause, "_has_approval_surface", lambda: True)
    requests = []
    monkeypatch.setattr(
        spend_pause, "request_tool_approval",
        lambda tool_name, reason, *, rule_key, approval_callback=None: (
            requests.append(rule_key) or {"approved": True, "user_approved": True}
        ),
    )

    assert spend_pause.authorize_spend(_gate_agent("20.00")).allowed is True

    assert requests == ["interactive-spend-through-40.00"]


def test_local_run_halts_at_five_dollars_through_the_real_config_loader(tmp_path, monkeypatch):
    """The card's fixture check: a local run with a $5 ceiling halts at $5."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "agent:\n  session_spend_ceiling_usd: 5.0\n", encoding="utf-8"
    )
    _pin_policy(monkeypatch, "gui")

    assert spend_pause.authorize_spend(_gate_agent("4.99")).allowed is True
    decision = spend_pause.authorize_spend(_gate_agent("5.00"))

    assert decision.allowed is False
    assert decision.turn_exit_reason == "session_spend_gate"
    assert "$5.00" in decision.message


def _iteration_agent(cost: str) -> SimpleNamespace:
    return SimpleNamespace(
        session_estimated_cost_usd=Decimal(cost),
        platform="cli",
        _drain_pending_redirect=lambda: None,
        _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None),
        _interrupt_requested=False,
        _touch_activity=lambda message: None,
        _budget_grace_call=False,
        iteration_budget=SimpleNamespace(consume=lambda: True),
        quiet_mode=True,
        _api_call_count=0,
    )


def _begin(monkeypatch, agent):
    import sys
    from types import ModuleType
    loop = ModuleType("agent.conversation_loop")
    loop._apply_active_turn_redirect = lambda *args: None
    loop._review_input_budget_exhausted = lambda agent: False
    monkeypatch.setitem(sys.modules, "agent.conversation_loop", loop)
    return begin_iteration(
        agent,
        messages=[], conversation_history=[], original_user_message="continue",
        api_call_count=0, interrupted=False, _turn_exit_reason="unknown",
    )


def test_iteration_local_gate_ends_the_turn_before_the_billable_call(monkeypatch):
    _pin_policy(monkeypatch, "gui")
    _pin_config(monkeypatch, session_spend_ceiling_usd="5")

    result = _begin(monkeypatch, _iteration_agent("5.00"))

    assert result.action == "break"
    assert result.api_call_count == 0
    assert result.failed is True
    assert result._turn_exit_reason == "session_spend_gate"
    assert "$5.00" in result.final_response
    assert "hard ceiling" in result.final_response


def test_iteration_oneshot_gate_ends_the_turn(monkeypatch):
    _pin_policy(monkeypatch, "oneshot")
    _pin_config(monkeypatch, session_spend_ceiling_usd="5")

    result = _begin(monkeypatch, _iteration_agent("6.20"))

    assert result.action == "break"
    assert result._turn_exit_reason == "session_spend_gate"
    assert "$6.20" in result.final_response
