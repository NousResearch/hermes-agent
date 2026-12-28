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
    CompactionDecision,
    CompactionGuard,
    CompactionSnapshot,
    block_kind,
    evaluate_compaction_decision,
)
from agent.compaction.guard import GuardSnapshot, Trigger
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
def test_transient_block_never_exhausts_an_overflow(snapshot: CompactionSnapshot, reason: str) -> None:
    assert block_kind(reason) == "transient"
    decision = evaluate_compaction_decision(snapshot, CompactionGuard(block_reason=reason))
    assert decision.counts_as_exhaustion is False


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
    decision = session.evaluate(_overflow_snapshot(policy), now_monotonic=now)
    assert decision.counts_as_exhaustion is False
    assert decision.reason != "ineffective"


def test_provider_confirmed_no_progress_does_reach_exhaustion() -> None:
    """Negative control for the property above: two passes that reclaim nothing trip the breaker."""
    policy = _policy()
    session = CompactionSession(policy)
    rows = [{"role": "user", "content": "x"}] * 6
    for _ in range(2):
        session.run(rows, trigger=Trigger.OVERFLOW, engine=_NoProgressEngine(), now_monotonic=1.0, now_wall=1.0)
    decision = session.evaluate(_overflow_snapshot(policy), now_monotonic=1.0)
    assert (decision.action, decision.counts_as_exhaustion) == ("skip_guard", True)


@_SETTINGS
@given(snapshot=_snapshots(lock_held=False), remaining=st.floats(min_value=1.0, max_value=3_600.0))
def test_session_structural_backoff_is_a_benign_skip_on_every_trigger(snapshot: CompactionSnapshot, remaining: float) -> None:
    session = CompactionSession(_policy())
    session.guard_snapshot = GuardSnapshot(structural_no_op_backoff_until=100.0 + remaining)
    decision = session.evaluate(snapshot, now_monotonic=100.0)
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
    decision = session.evaluate(snapshot, now_monotonic=100.0)
    if snapshot.is_overflow:
        assert decision.action not in {"skip_cooldown", "skip_guard"}
    elif snapshot.prompt_tokens >= snapshot.threshold_tokens:
        assert (decision.action, decision.is_benign_deferral) == ("skip_cooldown", True)


@_SETTINGS
@given(snapshot=_snapshots())
def test_session_with_compression_disabled_never_compacts(snapshot: CompactionSnapshot) -> None:
    decision = CompactionSession(_policy(enabled=False)).evaluate(snapshot, now_monotonic=0.0)
    assert (decision.action, decision.reason) == ("none", "disabled")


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


def _preflight_after_noop_pass(signal: str, request_tokens: int, window: int) -> Any:
    from agent.compaction.turn.preflight_flow import PreflightGateVerdict, TurnCompactionGuard, run_preflight_compression

    def _noop_pass(messages: Any, _system: Any, **_kw: Any) -> tuple[Any, str]:
        if signal == "lock":
            agent._compression_skipped_due_to_lock = "pid=1:tid=1:agent=1:nonce=holder"
        else:
            agent._compression_blocked_transient = signal
        return messages, "sys"

    persisted: list[Any] = []
    compressor = SimpleNamespace(threshold_tokens=1_000, context_length=window, should_compress=lambda _t: True)
    agent = SimpleNamespace(
        context_compressor=compressor, compression_enabled=True, model="m", provider="openrouter",
        base_url="https://openrouter.ai/api/v1", _compression_feasibility_checked=True, max_tokens=None,
        _emit_status=lambda _m: None, _compress_context=_noop_pass, session_id="s1", log_prefix="",
        iteration_budget=SimpleNamespace(refund=lambda: None), _interrupt_requested=False,
        _persist_session=lambda *a, **_k: persisted.append(a), _flush_status_buffer=lambda: None,
        _compression_skipped_due_to_lock=None, _compression_blocked_transient=None,
    )
    messages = [{"role": "user", "content": "old"}, {"role": "user", "content": "ask"}]
    verdict = PreflightGateVerdict(
        action="fallthrough", pending_moa_prepared_request=None, messages=messages, active_system_prompt="sys",
        conversation_history=None, api_call_count=1, compression_attempts=0, final_response=None, failed=False,
        _turn_exit_reason=None, _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=True, _last_preflight_pressure=None,
    )
    verdict = run_preflight_compression(
        agent, verdict, compressor=compressor, request_pressure_tokens=request_tokens, provider_overflow_preflight=True,
        defer_preflight=lambda _t: False, moa_prepared_request=None, system_message="sys", user_message="ask",
        max_compression_attempts=3, effective_task_id="t", turn_compaction_guard=TurnCompactionGuard(),
    )
    return verdict, persisted


_NOOP_SIGNALS = st.one_of(st.just("lock"), _TRANSIENT_REASONS.filter(lambda r: r.split(":")[0] in {"cooldown", "structural_backoff"}))


@_CONSUMER_SETTINGS
@given(signal=_NOOP_SIGNALS, window=st.integers(min_value=8_000, max_value=1_000_000), over=st.integers(1, 500_000))
def test_overflow_pass_that_noops_on_lock_or_transient_guard_defers_instead_of_exhausting(
    signal: str, window: int, over: int,
) -> None:
    verdict, persisted = _preflight_after_noop_pass(signal, window + over, window)
    assert verdict.action == "return"
    assert verdict.result.get("compression_exhausted") is not True
    assert verdict.result.get("compression_deferred") is True
    assert verdict.result.get("failed") is False
    assert verdict.compression_attempts == 0  # the no-op pass was refunded
    assert persisted  # the turn's rows survive the deferral


@_CONSUMER_SETTINGS
@given(signal=_NOOP_SIGNALS, window=st.integers(min_value=200_000, max_value=1_000_000))
def test_fitting_overflow_turn_is_sent_when_the_pass_noops_on_lock_or_guard(signal: str, window: int) -> None:
    verdict, _ = _preflight_after_noop_pass(signal, 5_000, window)
    assert verdict.action == "fallthrough"
    assert verdict.result is None
    assert verdict._provider_overflow_recovery_pending is False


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
