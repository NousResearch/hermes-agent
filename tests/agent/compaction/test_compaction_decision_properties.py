"""Hypothesis properties for ``agent.compaction.decision``, the one automatic-compaction verdict (no mocks).

Covers the evaluator's invariants, the ``CompactionSession.evaluate`` owner that feeds it real latches,
the rapid-refill strike bookkeeping it reads, and the pre-API overflow consumer that used to end a turn as
``compression_exhausted`` (the gateway resets the session on that) when the pass merely no-oped on a held
lock or a lapsing guard, while the overflow-recovery path deferred the same no-op.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.compaction.attempt import RAPID_REFILL_REASON, RAPID_REFILL_STRIKES, RefillWatch
from agent.compaction.decision import (
    OVERFLOW_DEFERRAL_CAP,
    CompactionDecision,
    CompactionGuard,
    CompactionSnapshot,
    block_kind,
    evaluate_compaction_decision,
)
from agent.compaction.guard import INEFFECTIVE_BREAKER_STRIKES, GuardSnapshot, Trigger
from agent.compaction.policy import CompactionPolicy
from agent.compaction.session import CompactionOutcome, CompactionSession, EngineResult

REPO = Path(__file__).resolve().parents[3]
_SETTINGS = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_CONSUMER_SETTINGS = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_TOKENS = st.integers(min_value=0, max_value=2_000_000)
_TRANSIENT_REASONS = st.one_of(
    st.builds(lambda s: f"cooldown:{s}", st.integers(1, 3_600)),
    st.builds(lambda s: f"structural_backoff:{s}", st.integers(1, 3_600)),
    st.sampled_from([RAPID_REFILL_REASON, "unread_rows"]),
)
_SELF_CLEARING_REASONS = _TRANSIENT_REASONS.filter(lambda r: r != "unread_rows")
_FATAL_REASONS = st.one_of(st.just("ineffective"), st.text(min_size=1, max_size=12).filter(
    lambda r: r.split(":", 1)[0] not in {"cooldown", "structural_backoff", "rapid_refill", "unread_rows"},
))
_GUARDS = st.builds(
    CompactionGuard,
    block_reason=st.one_of(st.none(), _TRANSIENT_REASONS, _FATAL_REASONS),
    min_new_messages=st.integers(0, 8),
    enabled=st.booleans(),
)


@st.composite
def _snapshots(draw: Any, **fixed: Any) -> CompactionSnapshot:
    fields: dict[str, Any] = {
        "prompt_tokens": draw(_TOKENS),
        "threshold_tokens": draw(_TOKENS),
        "context_window": draw(_TOKENS),
        "strategy": draw(st.sampled_from(["sync", "prepared", "native"])),
        "prepared_enabled": draw(st.booleans()),
        "lock_held": draw(st.booleans()),
        "turn_fits_window": draw(st.booleans()),
        "has_pending_prepared": draw(st.booleans()),
        "is_overflow": draw(st.booleans()),
        "new_messages_since_last_compaction": draw(st.integers(0, 50)),
        "post_truncation_tokens": draw(st.one_of(st.none(), _TOKENS)),
    }
    fields.update(fixed)
    return CompactionSnapshot(**fields)


# -- the evaluator -----------------------------------------------------------------------------------------


@_SETTINGS
@given(snapshot=_snapshots(), guard=_GUARDS)
def test_evaluator_is_pure_and_deterministic(snapshot: CompactionSnapshot, guard: CompactionGuard) -> None:
    before = (dataclasses.astuple(snapshot), dataclasses.astuple(guard))
    first = evaluate_compaction_decision(snapshot, guard)
    again = evaluate_compaction_decision(dataclasses.replace(snapshot), dataclasses.replace(guard))
    assert first == again == evaluate_compaction_decision(snapshot, guard)
    assert (dataclasses.astuple(snapshot), dataclasses.astuple(guard)) == before
    assert isinstance(first, CompactionDecision)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.action = "none"  # ty: ignore[invalid-assignment]
    # Exhaustion and deferral are exclusive; only a provider-proven overflow may exhaust.
    assert not (first.counts_as_exhaustion and first.is_benign_deferral)
    assert not first.counts_as_exhaustion or snapshot.is_overflow
    assert first.budget_tokens == (
        snapshot.context_window if snapshot.is_overflow and snapshot.context_window > 0 else snapshot.threshold_tokens
    )


@_SETTINGS
@given(
    snapshot=_snapshots(lock_held=True, turn_fits_window=True, is_overflow=False),
    guard=_GUARDS.filter(lambda g: g.enabled),
)
def test_fitting_turn_with_held_lock_is_always_a_benign_deferral(
    snapshot: CompactionSnapshot, guard: CompactionGuard,
) -> None:
    decision = evaluate_compaction_decision(snapshot, guard)
    if snapshot.prompt_tokens < snapshot.threshold_tokens:
        assert decision.action == "none"  # nothing to compact, so nothing to wait for
        return
    assert decision.action == "defer_lock"
    assert decision.is_benign_deferral is True
    assert decision.counts_as_exhaustion is False


@_SETTINGS
@given(snapshot=_snapshots(lock_held=True), guard=_GUARDS)
def test_held_lock_never_counts_as_exhaustion(snapshot: CompactionSnapshot, guard: CompactionGuard) -> None:
    decision = evaluate_compaction_decision(snapshot, guard)
    assert decision.counts_as_exhaustion is False
    assert decision.action in {"none", "defer_lock"}


@_SETTINGS
@given(data=st.data(), guard=_GUARDS.filter(lambda g: g.enabled))
def test_overflow_that_truncation_brought_under_threshold_needs_no_compaction(
    data: st.DataObject, guard: CompactionGuard,
) -> None:
    threshold = data.draw(st.integers(min_value=1, max_value=2_000_000))
    snapshot = data.draw(_snapshots(
        is_overflow=True, threshold_tokens=threshold,
        post_truncation_tokens=data.draw(st.integers(min_value=0, max_value=threshold - 1)),
    ))
    decision = evaluate_compaction_decision(snapshot, guard)
    assert decision.action == "none"
    assert decision.reason == "fits_after_truncation"
    assert decision.counts_as_exhaustion is False


@_SETTINGS
@given(snapshot=_snapshots(is_overflow=True), reason=_TRANSIENT_REASONS)
def test_transient_block_under_the_deferral_cap_never_exhausts_an_overflow(snapshot: CompactionSnapshot, reason: str) -> None:
    assert block_kind(reason) == "transient"
    snapshot = dataclasses.replace(snapshot, overflow_deferrals=min(snapshot.overflow_deferrals, OVERFLOW_DEFERRAL_CAP - 1))
    decision = evaluate_compaction_decision(snapshot, CompactionGuard(block_reason=reason))
    assert decision.counts_as_exhaustion is False


@_SETTINGS
@given(snapshot=_snapshots(is_overflow=True), reason=_SELF_CLEARING_REASONS, deferrals=st.integers(0, 10_000))
def test_self_clearing_latch_defers_an_overflow_without_limit(
    snapshot: CompactionSnapshot, reason: str, deferrals: int,
) -> None:
    decision = evaluate_compaction_decision(
        dataclasses.replace(snapshot, overflow_deferrals=deferrals), CompactionGuard(block_reason=reason),
    )
    assert decision.counts_as_exhaustion is False


@_SETTINGS
@given(
    snapshot=_snapshots(is_overflow=True, lock_held=False, turn_fits_window=False, post_truncation_tokens=None),
    deferrals=st.integers(0, 50),
)
def test_unread_rows_defers_an_overflow_a_bounded_number_of_turns(snapshot: CompactionSnapshot, deferrals: int) -> None:
    decision = evaluate_compaction_decision(
        dataclasses.replace(snapshot, overflow_deferrals=deferrals), CompactionGuard(block_reason="unread_rows"),
    )
    if deferrals < OVERFLOW_DEFERRAL_CAP:
        assert (decision.is_benign_deferral, decision.counts_as_exhaustion) == (True, False)
    else:
        assert (decision.action, decision.is_benign_deferral, decision.counts_as_exhaustion) == ("skip_guard", False, True)
        assert decision.reason == "unread_rows:deferral_cap"


@_SETTINGS
@given(
    snapshot=_snapshots(is_overflow=True, lock_held=False, turn_fits_window=False, post_truncation_tokens=None),
)
def test_only_the_ineffective_breaker_exhausts_an_overflow_over_the_window(snapshot: CompactionSnapshot) -> None:
    decision = evaluate_compaction_decision(snapshot, CompactionGuard(block_reason="ineffective"))
    assert (decision.action, decision.counts_as_exhaustion, decision.is_benign_deferral) == ("skip_guard", True, False)


@_SETTINGS
@given(snapshot=_snapshots(is_overflow=False, lock_held=False), min_new=st.integers(1, 8))
def test_auto_compaction_waits_for_new_messages_after_a_pass(snapshot: CompactionSnapshot, min_new: int) -> None:
    decision = evaluate_compaction_decision(snapshot, CompactionGuard(min_new_messages=min_new))
    if snapshot.prompt_tokens >= snapshot.threshold_tokens and snapshot.new_messages_since_last_compaction < min_new:
        assert (decision.action, decision.is_benign_deferral) == ("skip_cooldown", True)
    else:
        assert decision.reason != "too_few_new_messages"


# -- the session owner: real latches, real engine outcomes ------------------------------------------------


class _NetworkDownEngine:
    """An engine whose summary call fails the way a dropped connection does."""

    def count_tokens(self, messages: Any) -> int:
        return 10 * len(messages)

    def compact(self, messages: Any, **_kw: Any) -> EngineResult:
        raise ConnectionError("summary endpoint unreachable")


class _NoProgressEngine(_NetworkDownEngine):
    def compact(self, messages: Any, **_kw: Any) -> EngineResult:
        return EngineResult(messages=list(messages))


def _policy(*, enabled: bool = True) -> CompactionPolicy:
    return CompactionPolicy.from_config({"compression": {"enabled": enabled}}, 200_000)


def _overflow_snapshot(policy: CompactionPolicy) -> CompactionSnapshot:
    return CompactionSnapshot(
        prompt_tokens=policy.context_length + 1, threshold_tokens=policy.threshold, context_window=policy.context_length,
        strategy="sync", prepared_enabled=False, lock_held=False, turn_fits_window=False, has_pending_prepared=False,
        is_overflow=True, new_messages_since_last_compaction=0,
    )


@_CONSUMER_SETTINGS
@given(failures=st.integers(min_value=1, max_value=25), spacing=st.floats(min_value=0.0, max_value=5_000.0))
def test_transient_network_failures_never_reach_fatal_exhaustion(failures: int, spacing: float) -> None:
    policy = _policy()
    session = CompactionSession(policy)
    rows = [{"role": "user", "content": "x"}] * 6
    now = 1_000.0
    for _ in range(failures):
        report = session.run(rows, trigger=Trigger.OVERFLOW, engine=_NetworkDownEngine(), now_monotonic=now, now_wall=now)
        assert report.outcome is CompactionOutcome.ABORTED
        now += spacing
    assert session.guard_snapshot.ineffective_count == 0
    decision = session.evaluate(_overflow_snapshot(policy), now_monotonic=now, now_wall=now)
    assert decision.counts_as_exhaustion is False
    assert decision.reason != "ineffective"


def test_provider_confirmed_no_progress_trips_the_breaker_for_elective_passes() -> None:
    """Negative control for the property above: two passes that reclaim nothing trip the breaker, which holds
    elective passes fatally. A provider-proven overflow spends the breaker's probation probe instead of
    exhausting (#175918): one strike is dropped, so a probe that again reclaims nothing re-trips it."""
    policy = _policy()
    session = CompactionSession(policy)
    rows = [{"role": "user", "content": "x"}] * 6
    for _ in range(2):
        session.run(rows, trigger=Trigger.OVERFLOW, engine=_NoProgressEngine(), now_monotonic=1.0, now_wall=1.0)
    assert session.guard_snapshot.ineffective_count >= INEFFECTIVE_BREAKER_STRIKES
    elective = session.evaluate(dataclasses.replace(_overflow_snapshot(policy), is_overflow=False),
                                now_monotonic=1.0, now_wall=1.0)
    assert (elective.action, elective.reason) == ("skip_guard", "ineffective")
    overflow = session.evaluate(_overflow_snapshot(policy), now_monotonic=1.0, now_wall=1.0)
    assert (overflow.action, overflow.counts_as_exhaustion) == ("compact_sync", False)
    assert session.guard_snapshot.ineffective_count == INEFFECTIVE_BREAKER_STRIKES - 1
    session.run(rows, trigger=Trigger.OVERFLOW, engine=_NoProgressEngine(), now_monotonic=1.0, now_wall=1.0)
    again = session.evaluate(dataclasses.replace(_overflow_snapshot(policy), is_overflow=False),
                             now_monotonic=1.0, now_wall=1.0)
    assert (again.action, again.reason) == ("skip_guard", "ineffective")


@_SETTINGS
@given(snapshot=_snapshots(lock_held=False), remaining=st.floats(min_value=1.0, max_value=3_600.0))
def test_session_structural_backoff_is_a_benign_skip_on_every_trigger(snapshot: CompactionSnapshot, remaining: float) -> None:
    session = CompactionSession(_policy())
    session.guard_snapshot = GuardSnapshot(structural_no_op_backoff_until=100.0 + remaining)
    decision = session.evaluate(snapshot, now_monotonic=100.0, now_wall=100.0)
    if decision.action == "none":
        return
    assert (decision.action, decision.is_benign_deferral, decision.counts_as_exhaustion) == ("skip_guard", True, False)
    assert decision.reason.startswith("structural_backoff:")


@_SETTINGS
@given(snapshot=_snapshots(lock_held=False), latch=st.sampled_from(["cooldown", "refill"]))
def test_session_elective_latches_pause_auto_compaction_but_never_overflow_recovery(
    snapshot: CompactionSnapshot, latch: str,
) -> None:
    session = CompactionSession(_policy())
    session.guard_snapshot = (
        GuardSnapshot(summary_failure_cooldown_until=500.0) if latch == "cooldown" else GuardSnapshot(refill_tripped=True)
    )
    decision = session.evaluate(snapshot, now_monotonic=100.0, now_wall=100.0)
    if snapshot.is_overflow:
        assert decision.action not in {"skip_cooldown", "skip_guard"}
    elif snapshot.prompt_tokens >= snapshot.threshold_tokens:
        assert (decision.action, decision.is_benign_deferral) == ("skip_cooldown", True)


@_SETTINGS
@given(snapshot=_snapshots())
def test_session_with_compression_disabled_never_compacts(snapshot: CompactionSnapshot) -> None:
    decision = CompactionSession(_policy(enabled=False)).evaluate(snapshot, now_monotonic=0.0, now_wall=0.0)
    assert (decision.action, decision.reason) == ("none", "disabled")


_FINITE_TIME = st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False)
_GUARD_SNAPSHOTS = st.builds(
    GuardSnapshot,
    summary_failure_cooldown_until=_FINITE_TIME,
    structural_no_op_backoff_until=_FINITE_TIME,
    ineffective_count=st.integers(min_value=0, max_value=4),
    anti_thrash_recovery_deadline=_FINITE_TIME,
    anti_thrash_recovery_seconds=st.floats(min_value=1.0, max_value=86_400.0),
    refill_tripped=st.booleans(),
)


@_SETTINGS
@given(
    latches=_GUARD_SNAPSHOTS, tokens=_TOKENS, overflow=st.booleans(), enabled=st.booleans(), now=_FINITE_TIME,
)
def test_live_admission_is_decided_by_evaluate_with_one_latch_read(
    latches: GuardSnapshot, tokens: int, overflow: bool, enabled: bool, now: float,
) -> None:
    """``before_request`` (turn admission) and ``evaluate`` agree, and both apply exactly the latch update one
    ``evaluate_guard`` read makes (probation, recovery deadline) - or none when the latches cannot matter."""
    trigger = Trigger.OVERFLOW if overflow else Trigger.PRE_API
    admitted, judged, reference = (CompactionSession(_policy(enabled=enabled)) for _ in range(3))
    for session in (admitted, judged, reference):
        session.guard_snapshot = latches
    policy = admitted.policy
    gate = admitted.before_request(tokens, now_monotonic=now, now_wall=now, trigger=trigger)
    decision = judged.evaluate(
        CompactionSnapshot(
            prompt_tokens=tokens, threshold_tokens=policy.threshold, context_window=policy.context_length,
            strategy="sync", prepared_enabled=False, lock_held=False, turn_fits_window=False,
            has_pending_prepared=False, is_overflow=overflow, new_messages_since_last_compaction=0,
            post_truncation_tokens=tokens if overflow else None,
        ),
        now_monotonic=now, now_wall=now,
    )
    assert gate.allow is (decision.action == "compact_sync")
    if enabled and tokens >= policy.threshold:
        reference.evaluate_guard(trigger, now_monotonic=now, now_wall=now)
        assert gate.reason == (None if gate.allow else decision.reason)
    else:
        assert gate.reason == ("disabled" if not enabled else "below_threshold")
    assert admitted.guard_snapshot == judged.guard_snapshot == reference.guard_snapshot


@_SETTINGS
@given(latches=_GUARD_SNAPSHOTS, tokens=_TOKENS, now=_FINITE_TIME, stated=st.integers(min_value=8_000, max_value=150_000))
def test_overflow_recovery_admission_is_decided_by_evaluate(
    latches: GuardSnapshot, tokens: int, now: float, stated: int,
) -> None:
    session, reference = CompactionSession(_policy()), CompactionSession(_policy())
    session.guard_snapshot = reference.guard_snapshot = latches
    policy, gate = session.on_overflow(f"maximum context length is {stated} tokens", tokens, now_monotonic=now, now_wall=now)
    assert policy.context_length == stated
    reference_gate = reference.evaluate_guard(Trigger.OVERFLOW, now_monotonic=now, now_wall=now)
    assert (gate.allow, gate.reason) == (reference_gate.allow, reference_gate.reason)
    assert session.guard_snapshot == reference.guard_snapshot  # the recovery updates still land, once


@_SETTINGS
@given(latches=_GUARD_SNAPSHOTS, snapshot=_snapshots(lock_held=False), reason=st.one_of(_TRANSIENT_REASONS, _FATAL_REASONS))
def test_evaluate_uses_the_callers_admission_without_reading_the_latches_again(
    latches: GuardSnapshot, snapshot: CompactionSnapshot, reason: str,
) -> None:
    session = CompactionSession(_policy())
    session.guard_snapshot = latches
    decision = session.evaluate(snapshot, now_monotonic=10.0, now_wall=10.0, admission=(False, reason))
    assert session.guard_snapshot == latches
    assert decision == evaluate_compaction_decision(snapshot, CompactionGuard(block_reason=reason))


# -- rapid-refill strikes ---------------------------------------------------------------------------------


@_SETTINGS
@given(
    threshold=st.integers(min_value=10_000, max_value=1_000_000),
    passes=st.lists(
        st.tuples(st.floats(min_value=0.901, max_value=0.999), st.integers(min_value=0, max_value=3)),
        min_size=1, max_size=6,
    ),
)
def test_refill_strikes_survive_immediately_refilling_passes(threshold: int, passes: list[tuple[float, int]]) -> None:
    watch = RefillWatch()
    for done, (share, calls) in enumerate(passes, start=1):
        cleared = int(threshold * share)
        before = watch.strikes
        watch.note_cleared(cleared, threshold)  # a completed pass that left marginal headroom
        assert watch.strikes == before  # ...keeps the streak it is part of
        for step in range(calls):
            watch.note_reading(cleared + (threshold - cleared) * (step + 1) // (calls + 1), threshold)
        watch.note_over_threshold(threshold, threshold)  # crossed again within RAPID_REFILL_CALLS
        assert watch.strikes == done
        assert watch.tripped is (done >= RAPID_REFILL_STRIKES)


# -- the pre-API overflow consumer ------------------------------------------------------------------------


def _overflow_agent(window: int, compressor: Any = None) -> Any:
    """A host whose pass no-ops on the signal named in ``agent.next_signal`` (or commits when it is ``"commit"``,
    with the bookkeeping the real ``_compress_context`` does at a commit)."""

    def _pass(messages: Any, _system: Any, **_kw: Any) -> tuple[Any, str]:
        agent.passes += 1
        signal = agent.next_signal
        if signal == "commit":
            from agent.compaction.turn.preflight_flow import note_overflow_progress

            note_overflow_progress(agent)
            return [messages[-1]], "sys"
        if signal == "lock":
            agent._compression_skipped_due_to_lock = "pid=1:tid=1:agent=1:nonce=holder"
        else:
            agent._compression_blocked_transient = signal
        return messages, "sys"

    persisted: list[Any] = []
    if compressor is None:
        compressor = SimpleNamespace(threshold_tokens=1_000, context_length=window, should_compress=lambda _t: True)
    agent = SimpleNamespace(
        context_compressor=compressor, compression_enabled=True, model="m", provider="openrouter",
        base_url="https://openrouter.ai/api/v1", _compression_feasibility_checked=True, max_tokens=None,
        _compression_feasibility_route=None, _last_compression_timed_out=None,
        _emit_status=lambda _m: None, _compress_context=_pass, session_id="s1", log_prefix="",
        iteration_budget=SimpleNamespace(refund=lambda: None), _interrupt_requested=False,
        _persist_session=lambda *a, **_k: persisted.append(a), _flush_status_buffer=lambda: None,
        _compression_skipped_due_to_lock=None, _compression_blocked_transient=None, _safe_print=lambda *_a: None,
        _emit_warning=lambda _m: None, persisted=persisted, passes=0, next_signal=None,
    )
    return agent


def _overflow_turn(agent: Any, request_tokens: int, signal: Any = None) -> Any:
    """One provider-proven overflow turn's pre-API pass (fresh per-turn flags, as each turn starts)."""
    from agent.compaction.turn.preflight_flow import PreflightGateVerdict, TurnCompactionGuard, run_preflight_compression

    agent.next_signal, agent._compression_skipped_due_to_lock, agent._compression_blocked_transient = signal, None, None
    agent.persisted.clear()
    messages = [{"role": "user", "content": "old"}, {"role": "user", "content": "ask"}]
    verdict = PreflightGateVerdict(
        action="fallthrough", pending_moa_prepared_request=None, messages=messages, active_system_prompt="sys",
        conversation_history=None, api_call_count=1, compression_attempts=0, final_response=None, failed=False,
        _turn_exit_reason=None, _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=True, _last_preflight_pressure=None,
    )
    return run_preflight_compression(
        agent, verdict, compressor=agent.context_compressor, request_pressure_tokens=request_tokens,
        provider_overflow_preflight=True, defer_preflight=lambda _t: False, moa_prepared_request=None,
        system_message="sys", user_message="ask", max_compression_attempts=3, effective_task_id="t",
        turn_compaction_guard=TurnCompactionGuard(),
    )


def _deferred(verdict: Any) -> bool:
    result = verdict.result or {}
    return (verdict.action, result.get("compression_deferred"), result.get("compression_exhausted"), result.get("failed")) == (
        "return", True, None, False,
    )


def _exhausted(verdict: Any) -> bool:
    return verdict.action == "return" and (verdict.result or {}).get("compression_exhausted") is True


_NOOP_SIGNALS = st.one_of(st.just("lock"), _SELF_CLEARING_REASONS.filter(lambda r: r.split(":")[0] != "rapid_refill"))


@_CONSUMER_SETTINGS
@given(
    signal=_NOOP_SIGNALS, window=st.integers(min_value=8_000, max_value=1_000_000), over=st.integers(1, 500_000),
    turns=st.integers(1, 5),
)
def test_overflow_pass_that_noops_on_lock_or_lapsing_guard_defers_every_turn(
    signal: str, window: int, over: int, turns: int,
) -> None:
    agent = _overflow_agent(window)
    for _ in range(turns):
        verdict = _overflow_turn(agent, window + over, signal)
        assert _deferred(verdict), verdict.result
        assert verdict.compression_attempts == 0  # the no-op pass was refunded
        assert agent.persisted  # the turn's rows survive the deferral


@_CONSUMER_SETTINGS
@given(signal=_NOOP_SIGNALS, window=st.integers(min_value=200_000, max_value=1_000_000))
def test_fitting_overflow_turn_is_sent_when_the_pass_noops_on_lock_or_guard(signal: str, window: int) -> None:
    verdict = _overflow_turn(_overflow_agent(window), 5_000, signal)
    assert verdict.action == "fallthrough"
    assert verdict.result is None
    assert verdict._provider_overflow_recovery_pending is False


@_CONSUMER_SETTINGS
@given(window=st.integers(min_value=8_000, max_value=1_000_000), over=st.integers(1, 500_000), commit_after=st.integers(0, 3))
def test_persistent_unread_rows_defers_overflow_turns_only_up_to_the_cap(window: int, over: int, commit_after: int) -> None:
    """Rows that cannot be read re-arm ``unread_rows`` every turn; the overflow turn defers at most
    ``OVERFLOW_DEFERRAL_CAP`` times in a row, then exhausts. A committed pass starts a fresh streak."""
    agent = _overflow_agent(window)
    for _ in range(min(commit_after, OVERFLOW_DEFERRAL_CAP)):
        assert _deferred(_overflow_turn(agent, window + over, "unread_rows"))
    assert _overflow_turn(agent, window + over, "commit").action == "continue"
    for _ in range(OVERFLOW_DEFERRAL_CAP):
        assert _deferred(_overflow_turn(agent, window + over, "unread_rows"))
    assert _exhausted(_overflow_turn(agent, window + over, "unread_rows"))


_STREAK_SIGNALS = st.sampled_from(["lock", "unread_rows", "structural_backoff:30", "cooldown:60"])


@_CONSUMER_SETTINGS
@given(window=st.integers(min_value=8_000, max_value=1_000_000), signals=st.lists(_STREAK_SIGNALS, min_size=1, max_size=7))
def test_only_consecutive_unread_rows_deferrals_spend_the_cap(window: int, signals: list[str]) -> None:
    """A lock wait or a self-clearing pause is not a storage failure: it defers and clears the streak, so only an
    unbroken run of more than ``OVERFLOW_DEFERRAL_CAP`` ``unread_rows`` turns exhausts."""
    agent = _overflow_agent(window)
    run = 0
    for signal in signals:
        run = run + 1 if signal == "unread_rows" else 0
        verdict = _overflow_turn(agent, window + 1, signal)
        if run > OVERFLOW_DEFERRAL_CAP:
            assert _exhausted(verdict), (signals, verdict.result)
            return
        assert _deferred(verdict), (signals, verdict.result)


def test_lock_waits_before_an_unread_rows_turn_do_not_exhaust_it() -> None:
    agent = _overflow_agent(40_960)
    assert [_deferred(_overflow_turn(agent, 50_000, s)) for s in ("lock", "lock", "unread_rows")] == [True] * 3
    control = _overflow_agent(40_960)
    outcomes = [_overflow_turn(control, 50_000, "unread_rows") for _ in range(OVERFLOW_DEFERRAL_CAP + 1)]
    assert [_deferred(v) for v in outcomes[:-1]] == [True] * OVERFLOW_DEFERRAL_CAP
    assert _exhausted(outcomes[-1])


def _real_compressor(window: int) -> Any:
    from agent.compaction.context_compressor import ContextCompressor

    compressor = ContextCompressor(
        model="test-model", threshold_percent=0.5, protect_first_n=1, protect_last_n=1, quiet_mode=True,
        config_context_length=window, provider="test",
    )
    return compressor


@_CONSUMER_SETTINGS
@given(window=st.integers(min_value=32_000, max_value=400_000), over=st.integers(1, 500_000))
def test_overflow_admission_declined_by_structural_backoff_defers_with_the_real_guard(window: int, over: int) -> None:
    """The real compressor's admission declines on structural backoff before any pass runs; that lapsing latch
    must defer the overflow turn, not exhaust it (the gateway resets the session on exhaustion)."""
    compressor = _real_compressor(window)
    compressor._record_structural_no_op("nothing eligible", 2)
    agent = _overflow_agent(window, compressor)
    verdict = _overflow_turn(agent, compressor.context_length + over)
    assert agent.passes == 0  # admission declined: no pass ran
    assert _deferred(verdict), verdict.result
    assert agent._compression_blocked_transient is None  # the reason came from admission, read once


@_CONSUMER_SETTINGS
@given(window=st.integers(min_value=32_000, max_value=400_000), over=st.integers(1, 500_000))
def test_overflow_admission_takes_the_ineffective_breaker_probe(window: int, over: int) -> None:
    """A tripped breaker never declines a provider-proven overflow (#175918): admission spends the probation
    probe (one strike dropped, persisted through the real compressor) and the recovery pass runs, so the turn
    continues instead of ending ``compression_exhausted`` with nothing tried."""
    compressor = _real_compressor(window)
    compressor._record_ineffective_compression_verdict(INEFFECTIVE_BREAKER_STRIKES)
    agent = _overflow_agent(window, compressor)
    verdict = _overflow_turn(agent, compressor.context_length + over, "commit")
    assert agent.passes == 1
    assert not _exhausted(verdict), verdict.result
    assert compressor._ineffective_compression_count == INEFFECTIVE_BREAKER_STRIKES - 1
    assert compressor.should_compress(compressor.threshold_tokens + 1) is True  # elective sees one strike


# -- rolling-update safety --------------------------------------------------------------------------------


def test_decision_module_imports_only_the_standard_library() -> None:
    """Fresh interpreter: importing the module adds nothing outside the stdlib beyond itself."""
    probe = (
        "import json, sys\n"
        "import agent.compaction\n"
        "before = set(sys.modules)\n"
        "import agent.compaction.decision\n"
        "added = sorted(set(sys.modules) - before)\n"
        "print(json.dumps(added))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], cwd=REPO, capture_output=True, text=True, check=True, timeout=120,
    ).stdout
    added = json.loads(out.strip().splitlines()[-1])
    foreign = [m for m in added if m != "agent.compaction.decision" and m.split(".")[0] not in sys.stdlib_module_names]
    assert "agent.compaction.decision" in added
    assert foreign == []
