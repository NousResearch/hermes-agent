"""Hypothesis property tests verifying ContextCompressor delegates policy & guard decisions cleanly (zero mocks)."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from agent.compaction import CompactionPolicy, Trigger, compute_tail_budget, compute_threshold
from agent.compaction.context_compressor_tail import lean_tail_budget
from agent.context_compressor import ContextCompressor


@given(
    ctx=st.integers(min_value=2_000, max_value=1_000_000),
    pct=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    max_tokens=st.one_of(st.none(), st.integers(min_value=0, max_value=64_000)),
)
def test_compressor_threshold_matches_policy_compute_threshold(ctx: int, pct: float, max_tokens: int | None):
    eff = ContextCompressor._effective_input_window(ctx, max_tokens)
    assert ContextCompressor._compute_threshold_tokens(ctx, pct, max_tokens) == compute_threshold(eff, pct)


@given(
    ctx=st.integers(min_value=2_000, max_value=1_000_000),
    threshold=st.integers(min_value=1, max_value=1_000_000),
)
def test_lean_tail_budget_matches_policy_compute_tail_budget(ctx: int, threshold: int):
    assert lean_tail_budget(ctx, threshold) == compute_tail_budget(ctx, threshold)


@given(
    ctx=st.integers(min_value=8_000, max_value=512_000),
    pct=st.floats(min_value=0.20, max_value=0.90, allow_nan=False, allow_infinity=False),
)
def test_compressor_policy_property_matches_resolved_fields(ctx: int, pct: float):
    comp = ContextCompressor(model="test-model", threshold_percent=pct, config_context_length=ctx, quiet_mode=True)
    pol = comp.policy
    assert isinstance(pol, CompactionPolicy)
    assert pol.context_length == comp.context_length
    assert pol.threshold == comp.threshold_tokens
    assert pol.tail_budget == comp.tail_token_budget
    assert pol.max_summary_tokens == comp.max_summary_tokens


@given(
    cooldown_remaining=st.floats(min_value=1.0, max_value=600.0, allow_nan=False, allow_infinity=False),
    trigger=st.sampled_from([Trigger.PRE_API, Trigger.IDLE, Trigger.OVERFLOW, Trigger.MANUAL]),
)
def test_evaluate_guard_respects_trigger_class_and_cooldown(cooldown_remaining: float, trigger: Trigger):
    comp = ContextCompressor(model="test-model", config_context_length=128_000, quiet_mode=True)
    now = 1_000.0
    comp._summary_failure_cooldown_until = now + cooldown_remaining
    decision = comp.evaluate_guard(trigger=trigger, now_monotonic=now, now_wall=now)
    if trigger in (Trigger.MANUAL, Trigger.OVERFLOW):
        assert decision.allow is True
    else:
        assert decision.allow is False
        assert decision.reason is not None and decision.reason.startswith("cooldown:")
