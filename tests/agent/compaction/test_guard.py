"""Unit and counterexample-replay tests for ``agent.compaction.guard``."""

from __future__ import annotations

import pytest

from agent.compaction import compaction_events
from agent.compaction.context_compressor_refill import RAPID_REFILL_REASON
from agent.compaction.guard import (
    GuardSnapshot,
    Trigger,
    TriggerClass,
    block_reason,
    evaluate_local,
    is_tripped,
    trigger_class,
)


def test_trigger_vocabulary_matches_compaction_events_surface():
    assert compaction_events._TRIGGERS == frozenset(t.value for t in Trigger)
    assert compaction_events._TRIGGER_CLASS_VALUES == frozenset(c.value for c in TriggerClass)
    assert trigger_class(Trigger.MANUAL) is TriggerClass.MANUAL
    assert trigger_class(Trigger.OVERFLOW) is TriggerClass.OVERFLOW
    assert trigger_class(Trigger.PROVIDER) is TriggerClass.PROVIDER
    assert trigger_class(Trigger.PRE_API) is TriggerClass.AUTO
    assert trigger_class(Trigger.POST_TOOL) is TriggerClass.AUTO
    assert trigger_class("not_a_real_trigger") is TriggerClass.UNKNOWN


def test_priority_order_and_ignore_cooldown_contract():
    snap = GuardSnapshot(
        summary_failure_cooldown_until=150.0,
        structural_no_op_backoff_until=130.0,
        ineffective_count=2,
        refill_tripped=True,
    )
    # Elective: cooldown wins first.
    assert block_reason(snap, now_monotonic=100.0, ignore_cooldown=False) == "cooldown:50"
    d_elective = evaluate_local(snap, now_monotonic=100.0, now_wall=1000.0, ignore_cooldown=False)
    assert not d_elective.allow and d_elective.reason == "cooldown:50"

    # Overflow (ignore_cooldown=True): cooldown bypassed, structural_backoff MUST NOT be bypassed.
    assert block_reason(snap, now_monotonic=100.0, ignore_cooldown=True) == "structural_backoff:30"
    d_overflow = evaluate_local(snap, now_monotonic=100.0, now_wall=1000.0, ignore_cooldown=True)
    assert not d_overflow.allow and d_overflow.reason == "structural_backoff:30"

    # After structural backoff lapses, ineffective breaker still blocks overflow.
    assert block_reason(snap, now_monotonic=135.0, ignore_cooldown=True) == "ineffective"
    d_tripped = evaluate_local(snap, now_monotonic=135.0, now_wall=1000.0, ignore_cooldown=True)
    assert not d_tripped.allow and d_tripped.reason == "ineffective"
    assert d_tripped.new_recovery_deadline == pytest.approx(1600.0)


def test_backward_wall_clock_jump_clamps_recovery_deadline_counterexample_replay():
    """Replay of TLC Inv_RecoveryDeadlineBounded counterexample: if the wall clock jumps
    backward after the recovery deadline was armed, the guard clamps the deadline to at most
    one recovery window ahead instead of stranding the session for hours."""
    # Armed at wall=2000 with 600s window -> deadline=2600; NTP jumps wall back to 1000.
    snap = GuardSnapshot(
        ineffective_count=2,
        anti_thrash_recovery_deadline=2600.0,
        anti_thrash_recovery_seconds=600.0,
    )
    decision = evaluate_local(snap, now_monotonic=100.0, now_wall=1000.0)
    assert not decision.allow
    assert decision.reason == "ineffective"
    assert decision.new_recovery_deadline is not None
    assert decision.new_recovery_deadline == pytest.approx(1600.0)
    assert decision.new_recovery_deadline - 1000.0 <= 600.0


def test_probation_probe_drops_strikes_to_one_and_disarms_deadline():
    snap = GuardSnapshot(
        ineffective_count=2,
        anti_thrash_recovery_deadline=1600.0,
        anti_thrash_recovery_seconds=600.0,
    )
    decision = evaluate_local(snap, now_monotonic=100.0, now_wall=1600.0)
    assert decision.allow
    assert decision.reason is None
    assert decision.probe_released
    assert decision.new_recovery_deadline == 0.0
    assert decision.new_ineffective_count == 1
    assert not is_tripped(decision.new_ineffective_count)


def test_rapid_refill_blocks_elective_but_allows_overflow_and_disarms_stale_deadline():
    snap = GuardSnapshot(
        ineffective_count=0,
        anti_thrash_recovery_deadline=1600.0,
        refill_tripped=True,
    )
    elective = evaluate_local(snap, now_monotonic=100.0, now_wall=1000.0, ignore_cooldown=False)
    assert not elective.allow and elective.reason == RAPID_REFILL_REASON
    assert elective.new_recovery_deadline == 0.0

    overflow = evaluate_local(snap, now_monotonic=100.0, now_wall=1000.0, ignore_cooldown=True)
    assert overflow.allow and overflow.reason is None
    assert overflow.new_recovery_deadline == 0.0
