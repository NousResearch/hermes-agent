"""Hypothesis property and stateful tests for ``agent.compaction.guard`` (no mocks)."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from agent.compaction.ui import display
from agent.compaction.attempt import RAPID_REFILL_REASON
from agent.compaction.guard import (
    INEFFECTIVE_BREAKER_STRIKES,
    GuardDecision,
    GuardSnapshot,
    Trigger,
    TriggerClass,
    block_reason,
    evaluate_local,
    is_tripped,
    trigger_class,
)

_FINITE_TIME = st.floats(min_value=0.0, max_value=1e9, allow_nan=False, allow_infinity=False)
_POSITIVE_WINDOW = st.floats(min_value=1.0, max_value=86_400.0, allow_nan=False, allow_infinity=False)
_SNAPSHOTS = st.builds(
    GuardSnapshot,
    summary_failure_cooldown_until=_FINITE_TIME,
    structural_no_op_backoff_until=_FINITE_TIME,
    ineffective_count=st.integers(min_value=0, max_value=5),
    anti_thrash_recovery_deadline=_FINITE_TIME,
    anti_thrash_recovery_seconds=_POSITIVE_WINDOW,
    refill_tripped=st.booleans(),
)


def test_trigger_vocabulary_matches_compaction_events_surface():
    triggers, _, trigger_class_values, _ = display._trigger_vocabulary()
    assert triggers == frozenset(t.value for t in Trigger)
    assert trigger_class_values == frozenset(c.value for c in TriggerClass)


@given(name=st.text(max_size=40))
def test_trigger_class_total_and_consistent_with_events(name: str):
    cls = trigger_class(name)
    assert isinstance(cls, TriggerClass)
    triggers, trigger_classes, _, _ = display._trigger_vocabulary()
    if name in triggers:
        expected = trigger_classes.get(name, TriggerClass.AUTO.value)
        assert cls.value == expected
    else:
        assert cls is TriggerClass.UNKNOWN


@given(
    snap=_SNAPSHOTS,
    now_mono=_FINITE_TIME,
    now_wall=_FINITE_TIME,
    ignore_cooldown=st.booleans(),
)
@settings(max_examples=300)
def test_guard_decision_agreement_and_priority_properties(
    snap: GuardSnapshot, now_mono: float, now_wall: float, ignore_cooldown: bool,
):
    decision = evaluate_local(
        snap, now_monotonic=now_mono, now_wall=now_wall, ignore_cooldown=ignore_cooldown,
    )
    reason = block_reason(snap, now_monotonic=now_mono, ignore_cooldown=ignore_cooldown)

    # 1. Decision self-consistency: allow iff reason is None.
    assert decision.allow == (decision.reason is None)

    # 2. ignore_cooldown=True NEVER blocks on cooldown or rapid_refill.
    if ignore_cooldown:
        assert decision.reason is None or not decision.reason.startswith("cooldown:")
        assert decision.reason != RAPID_REFILL_REASON
        assert reason is None or not reason.startswith("cooldown:")
        assert reason != RAPID_REFILL_REASON

    # 3. Priority order: cooldown > structural_backoff > ineffective > rapid_refill. A provider-proven
    #    overflow (ignore_cooldown) is never refused as ineffective: it takes the probation probe (#175918).
    cooldown_active = (not ignore_cooldown) and (snap.summary_failure_cooldown_until > now_mono)
    structural_active = snap.structural_no_op_backoff_until > now_mono
    if cooldown_active:
        assert not decision.allow and decision.reason is not None and decision.reason.startswith("cooldown:")
        assert reason is not None and reason.startswith("cooldown:")
    elif structural_active:
        # Structural no-op backoff is NEVER bypassed by ignore_cooldown.
        assert not decision.allow and decision.reason is not None and decision.reason.startswith("structural_backoff:")
        assert reason is not None and reason.startswith("structural_backoff:")
    elif is_tripped(snap.ineffective_count):
        assert reason == (None if ignore_cooldown else "ineffective")
        if ignore_cooldown:
            assert decision.allow and decision.probe_released
        if decision.probe_released:
            # Probation probe genuinely admits the pass even if refill_tripped is also set.
            assert decision.allow and decision.reason is None
            assert decision.new_recovery_deadline == 0.0
            assert decision.new_ineffective_count == 1
        else:
            assert not decision.allow and decision.reason == "ineffective"
            effective_deadline = (
                decision.new_recovery_deadline
                if decision.new_recovery_deadline is not None
                else snap.anti_thrash_recovery_deadline
            )
            assert effective_deadline > 0.0
            # Backward wall-clock jump clamp: never wait more than one recovery window.
            assert effective_deadline - now_wall <= snap.anti_thrash_recovery_seconds + 1e-6
    else:
        # Not tripped: any stale recovery deadline is disarmed.
        if snap.anti_thrash_recovery_deadline != 0.0:
            assert decision.new_recovery_deadline == 0.0
        if snap.refill_tripped and not ignore_cooldown:
            assert not decision.allow and decision.reason == RAPID_REFILL_REASON
        else:
            assert decision.allow and decision.reason is None


@given(
    now_wall=st.floats(min_value=1.0, max_value=1e9, allow_nan=False, allow_infinity=False),
    jump_back=st.floats(min_value=1.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    window=_POSITIVE_WINDOW,
    refill_tripped=st.booleans(),
)
def test_backward_clock_jump_always_clamps_within_one_window(
    now_wall: float, jump_back: float, window: float, refill_tripped: bool,
):
    armed_at = now_wall + jump_back
    snap = GuardSnapshot(
        ineffective_count=INEFFECTIVE_BREAKER_STRIKES,
        anti_thrash_recovery_deadline=armed_at + window,
        anti_thrash_recovery_seconds=window,
        refill_tripped=refill_tripped,
    )
    decision = evaluate_local(snap, now_monotonic=100.0, now_wall=now_wall)
    assert not decision.allow and decision.reason == "ineffective"
    assert decision.new_recovery_deadline is not None
    assert decision.new_recovery_deadline - now_wall <= window + 1e-6


@given(refill_tripped=st.booleans(), ignore_cooldown=st.booleans(), strikes=st.integers(min_value=2, max_value=5))
def test_elapsed_recovery_probe_admits_even_when_rapid_refill_is_set(
    refill_tripped: bool, ignore_cooldown: bool, strikes: int,
):
    snap = GuardSnapshot(
        ineffective_count=strikes,
        anti_thrash_recovery_deadline=1600.0,
        anti_thrash_recovery_seconds=600.0,
        refill_tripped=refill_tripped,
    )
    decision = evaluate_local(snap, now_monotonic=100.0, now_wall=1600.0, ignore_cooldown=ignore_cooldown)
    assert decision.allow and decision.reason is None
    assert decision.probe_released
    assert decision.new_recovery_deadline == 0.0
    assert decision.new_ineffective_count == 1


class GuardStateMachine(RuleBasedStateMachine):
    """Stateful Hypothesis model mirroring CompactionGuard.tla invariants against real guard code."""

    def __init__(self) -> None:
        super().__init__()
        self.mono_now = 100.0
        self.wall_now = 1000.0
        self.window = 600.0
        self.cooldown_until = 0.0
        self.structural_until = 0.0
        self.ineffective = 0
        self.recovery_deadline = 0.0
        self.refill_tripped = False
        self.last_decision: GuardDecision | None = None
        self.last_ignore_cd = False

    def _snapshot(self) -> GuardSnapshot:
        return GuardSnapshot(
            summary_failure_cooldown_until=self.cooldown_until,
            structural_no_op_backoff_until=self.structural_until,
            ineffective_count=self.ineffective,
            anti_thrash_recovery_deadline=self.recovery_deadline,
            anti_thrash_recovery_seconds=self.window,
            refill_tripped=self.refill_tripped,
        )

    @rule(dt=st.floats(min_value=0.0, max_value=900.0, allow_nan=False, allow_infinity=False))
    def tick(self, dt: float) -> None:
        self.mono_now += dt
        self.wall_now += dt
        self.last_decision = None

    @rule(back=st.floats(min_value=1.0, max_value=900.0, allow_nan=False, allow_infinity=False))
    def wall_jump_back(self, back: float) -> None:
        self.wall_now = max(0.0, self.wall_now - back)
        self.last_decision = None

    @rule()
    def set_cooldown(self) -> None:
        self.cooldown_until = self.mono_now + self.window
        self.last_decision = None

    @rule()
    def set_structural_backoff(self) -> None:
        self.structural_until = self.mono_now + self.window
        self.last_decision = None

    @rule()
    def record_ineffective(self) -> None:
        self.ineffective = min(self.ineffective + 1, 5)
        self.last_decision = None

    @rule()
    def record_completed(self) -> None:
        self.structural_until = 0.0
        self.last_decision = None

    @rule()
    def toggle_refill(self) -> None:
        self.refill_tripped = not self.refill_tripped
        self.last_decision = None

    @rule(ignore_cooldown=st.booleans())
    def evaluate(self, ignore_cooldown: bool) -> None:
        d = evaluate_local(
            self._snapshot(),
            now_monotonic=self.mono_now,
            now_wall=self.wall_now,
            ignore_cooldown=ignore_cooldown,
        )
        if d.new_recovery_deadline is not None:
            self.recovery_deadline = d.new_recovery_deadline
        if d.new_ineffective_count is not None:
            self.ineffective = d.new_ineffective_count
        self.last_decision = d
        self.last_ignore_cd = ignore_cooldown

    @invariant()
    def post_eval_invariants(self) -> None:
        d = self.last_decision
        if d is None:
            return
        assert d.allow == (d.reason is None)
        if self.last_ignore_cd:
            assert d.reason is None or not d.reason.startswith("cooldown:")
            assert d.reason != RAPID_REFILL_REASON
        if d.reason == "ineffective":
            assert self.recovery_deadline > 0.0
            assert self.recovery_deadline - self.wall_now <= self.window + 1e-6
        if d.allow:
            assert self.recovery_deadline == 0.0
            assert not is_tripped(self.ineffective)


TestGuardStateMachine = GuardStateMachine.TestCase
TestGuardStateMachine.settings = settings(max_examples=100, stateful_step_count=30)
