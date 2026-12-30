"""One owner answers "is the primary's rate-limit cooldown still running?".

``primary_still_benched`` (gateway eviction) and ``restore_primary_runtime`` (turn start) each act
on that answer; if one of them reads the deadline differently, a turn can return to a primary the
other still holds on its fallback. Config refresh (``apply_fallback_chain_to_agent``) intentionally
updates the chain even during a cooldown so turn-start reconsideration honors removals/reordering.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from hypothesis import example, given, strategies as st

from agent import agent_runtime_helpers
from agent.fallback_cooldown import is_rate_limit_cooldown_active, primary_still_benched
from hermes_cli.fallback_config import apply_fallback_chain_to_agent

MISSING = object()
NO_COOLDOWN = [MISSING, None, 0]

clocks = st.integers(1, 10**7).map(float)
offsets = st.integers(-3600, 3600).map(float)
wall_steps = st.integers(-3600, 3600).map(float)


def _agent(until):
    agent = SimpleNamespace(
        _fallback_activated=True, _pre_agent_fallback=False, _fallback_chain=["old"], _fallback_model="old",
        _primary_runtime={"provider": "custom", "model": "primary-model", "base_url": "http://127.0.0.1:9/v1"},
    )
    if until is not MISSING:
        agent._rate_limited_until = until
    return agent


def _restore_holds(until) -> bool:
    """True when the turn start stops at the cooldown, before it consults the primary's pool."""
    with patch.object(agent_runtime_helpers, "_primary_reset_gate_blocks", return_value=(True, None, False)) as next_gate:
        assert agent_runtime_helpers.restore_primary_runtime(_agent(until)) is False
    return not next_gate.called


def _verdicts(until, now, wall_step=0.0) -> dict[str, bool]:
    with patch("hermes_time.deadline_clock", return_value=now), patch("time.time", return_value=1.8e9 + now + wall_step):
        return {
            "owner": is_rate_limit_cooldown_active(_agent(until)),
            "eviction": primary_still_benched(_agent(until)),
            "restore": _restore_holds(until),
        }


@given(clocks, offsets, wall_steps)
@example(1000.0, 0.0, 0.0)
@example(1000.0, 1.0, -3600.0)
@example(1000.0, -1.0, 3600.0)
def test_every_consumer_holds_exactly_until_the_deadline(now, offset, wall_step):
    """Held strictly before the deadline, free at it, whatever the wall clock does."""
    assert set(_verdicts(now + offset, now, wall_step).values()) == {offset > 0}


@pytest.mark.parametrize("until", NO_COOLDOWN, ids=["missing", "none", "zero"])
@given(clocks)
def test_no_recorded_cooldown_holds_nothing(until, now):
    """``None`` is a stored "no cooldown" (``GatewayAgent`` writes it), not an error at turn start."""
    assert set(_verdicts(until, now).values()) == {False}


@given(clocks, st.integers(1, 3600).map(float), offsets)
def test_verdict_follows_the_clock_across_a_step(now, remaining, step):
    """One armed deadline, clock moved either way: the owner's explicit-time answer is what consumers do."""
    until, later = now + remaining, now + step
    assert set(_verdicts(until, later).values()) == {is_rate_limit_cooldown_active(_agent(until), now=later)} == {step < remaining}


def test_explicit_time_is_not_replaced_by_the_clock():
    """``now=0.0`` is a time, not an omitted one."""
    with patch("hermes_time.deadline_clock", return_value=100.0):
        assert is_rate_limit_cooldown_active(_agent(50.0), now=0.0) is True
        assert is_rate_limit_cooldown_active(_agent(50.0)) is False


def test_eviction_still_covers_more_than_the_cooldown():
    """An expired cooldown does not unbench a rejected primary or a resolution-time fallback."""
    rejected, pre_agent = _agent(0), _agent(0)
    rejected._entitlement_rejected_models = {("custom", "primary-model")}
    pre_agent._pre_agent_fallback = True
    for agent in (rejected, pre_agent):
        assert not is_rate_limit_cooldown_active(agent)
        assert primary_still_benched(agent)


def test_apply_fallback_chain_refreshes_during_active_cooldown():
    """Config edits apply even while a cooldown holds an active fallback, without resetting
    activation state or the live cursor before turn-start reconciliation runs."""
    with patch("hermes_time.deadline_clock", return_value=100.0):
        agent = _agent(500.0)
        agent._fallback_index = 1
        assert is_rate_limit_cooldown_active(agent) is True
        apply_fallback_chain_to_agent(agent, ["new"])
        assert agent._fallback_chain == ["new"]
        assert agent._fallback_model == "new"
        assert agent._fallback_activated is True
        assert agent._fallback_index == 1
