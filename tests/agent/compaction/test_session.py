"""Hypothesis property and stateful tests for ``agent.compaction.session`` (no mocks).

Engines here are small real implementations of ``EngineAdapter`` / ``ContextEngine``.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from agent.compaction.guard import GuardDecision, GuardSnapshot, Trigger, is_tripped
from agent.compaction.policy import CompactionPolicy
from agent.compaction.session import (
    SUMMARY_FAILURE_COOLDOWN_SECONDS,
    CompactionOutcome,
    CompactionReport,
    CompactionSession,
    ContextEngineAdapter,
    EngineResult,
)
from agent.context_engine.contract import ContextEngine

_MODES = ("compacted", "fallback", "aborted", "grew", "nothing", "raises")
_TRIGGERS = st.sampled_from([Trigger.PRE_API, Trigger.OVERFLOW, Trigger.MANUAL, Trigger.POST_TOOL, Trigger.IDLE])
_WINDOWS = st.integers(min_value=8_000, max_value=2_000_000)
_TIME = st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False)


def _chars(messages: Sequence[Mapping[str, Any]]) -> int:
    return sum(len(str(m.get("content", ""))) for m in messages)


def _rows(n: int) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"row {i} " + "x" * 40} for i in range(n)]


class ScriptedEngine:
    """An ``EngineAdapter`` whose next pass does exactly what ``mode`` says."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.calls: list[dict[str, Any]] = []

    def count_tokens(self, messages: Sequence[Mapping[str, Any]]) -> int:
        return _chars(messages)

    def compact(
        self, messages: list[dict[str, Any]], *, current_tokens: int, focus: str | None, force: bool,
        bypass_cooldown: bool,
    ) -> EngineResult:
        self.calls.append({"force": force, "bypass_cooldown": bypass_cooldown, "focus": focus,
                           "current_tokens": current_tokens})
        summary = [{"role": "user", "content": "summary"}]
        if self.mode == "compacted":
            return EngineResult(summary + messages[-1:])
        if self.mode == "fallback":
            return EngineResult(summary + messages[-1:], fallback_used=True)
        if self.mode == "aborted":
            return EngineResult(messages, aborted=True)
        if self.mode == "grew":
            return EngineResult([*messages, {"role": "user", "content": "y" * 500}])
        if self.mode == "nothing":
            return EngineResult(list(messages))
        raise RuntimeError("engine exploded")


class TailEngine(ContextEngine):
    """A minimal third-party plugin engine: keeps the last two rows."""

    @property
    def name(self) -> str:
        return "tail"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens", 0))

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return True

    def compress(
        self, messages: list[dict[str, Any]], current_tokens: int | None = None, focus_topic: str | None = None,
        force: bool = False, memory_context: str = "",
    ) -> list[dict[str, Any]]:
        return messages[-2:]


def _policy(window: int = 200_000, *, enabled: bool = True) -> CompactionPolicy:
    return CompactionPolicy.from_config({"compression": {"enabled": enabled}}, window)


def _is_clean(session: CompactionSession) -> bool:
    return (
        session.guard_snapshot == GuardSnapshot()
        and session.compaction_count == 0
        and session.last_prompt_tokens == 0
    )


# -- properties ------------------------------------------------------------------------------


@given(window=_WINDOWS, tokens=st.integers(min_value=0, max_value=3_000_000), now=_TIME)
def test_before_request_admits_exactly_at_or_above_threshold_on_clean_state(window: int, tokens: int, now: float):
    session = CompactionSession(_policy(window))
    decision = session.before_request(tokens, now_monotonic=now, now_wall=now)
    assert decision.allow == (tokens >= session.policy.threshold)
    assert decision.allow == (decision.reason is None)
    assert session.last_prompt_tokens == tokens


@given(window=_WINDOWS, tokens=st.integers(min_value=0, max_value=3_000_000), now=_TIME)
def test_disabled_policy_refuses_every_automatic_trigger(window: int, tokens: int, now: float):
    session = CompactionSession(_policy(window, enabled=False))
    assert session.before_request(tokens, now_monotonic=now, now_wall=now).reason == "disabled"
    _, decision = session.on_overflow("maximum context length is 32768 tokens", tokens, now_monotonic=now, now_wall=now)
    assert decision.reason == "disabled"
    assert session.manual_check(10).allow  # /compress still works


@given(window=_WINDOWS, stated=st.integers(min_value=1024, max_value=10_000_000), now=_TIME)
def test_on_overflow_never_raises_the_context_length(window: int, stated: int, now: float):
    session = CompactionSession(_policy(window))
    before = session.policy
    msg = f"This model's maximum context length is {stated} tokens. However, you requested more."
    policy, decision = session.on_overflow(msg, stated + 1, now_monotonic=now, now_wall=now)
    assert policy is session.policy
    assert policy.context_length == min(before.context_length, stated)
    assert 1 <= policy.threshold <= before.threshold
    assert policy.threshold < policy.context_length or policy.context_length <= 1
    assert policy.input_window <= policy.context_length
    assert decision.allow


@given(now=_TIME, remaining=st.floats(min_value=1.0, max_value=600.0, allow_nan=False))
def test_overflow_bypasses_cooldown_but_pre_api_does_not(now: float, remaining: float):
    session = CompactionSession(_policy())
    session.guard_snapshot = GuardSnapshot(summary_failure_cooldown_until=now + remaining)
    assert not session.before_request(10**7, now_monotonic=now, now_wall=now).allow
    _, decision = session.on_overflow("prompt is too long", 10**7, now_monotonic=now, now_wall=now)
    assert decision.allow


@given(
    count=st.integers(min_value=0, max_value=50),
    min_messages=st.integers(min_value=0, max_value=20),
    strikes=st.integers(min_value=0, max_value=5),
    cooldown=_TIME,
)
def test_manual_clears_latches_and_refuses_only_on_too_few_messages(
    count: int, min_messages: int, strikes: int, cooldown: float,
):
    session = CompactionSession(_policy())
    session.guard_snapshot = GuardSnapshot(
        summary_failure_cooldown_until=cooldown, structural_no_op_backoff_until=cooldown,
        ineffective_count=strikes, anti_thrash_recovery_deadline=cooldown, refill_tripped=True,
    )
    decision = session.manual_check(count, min_messages=min_messages)
    assert decision.allow == (count >= min_messages)
    assert session.guard_snapshot == GuardSnapshot()


@given(mode=st.sampled_from(_MODES), trigger=_TRIGGERS, n=st.integers(min_value=1, max_value=12), now=_TIME)
@settings(max_examples=200)
def test_run_report_is_consistent(mode: str, trigger: Trigger, n: int, now: float):
    session = CompactionSession(_policy())
    rows = _rows(n)
    engine = ScriptedEngine(mode)
    report = session.run(rows, trigger=trigger, engine=engine, now_monotonic=now, now_wall=now, focus="db")
    assert isinstance(report, CompactionReport)
    assert report.before_rows == n and report.before_tokens == _chars(rows)
    assert report.after_rows == len(report.messages)
    if report.changed:
        assert report.after_tokens < report.before_tokens
        assert session.compaction_count == 1 and session.last_prompt_tokens == report.after_tokens
    else:
        assert report.messages == rows and report.after_tokens == report.before_tokens
        assert session.compaction_count == 0
    assert (report.error is not None) == (mode == "raises")
    if engine.calls:
        call = engine.calls[0]
        assert call["force"] == (trigger is Trigger.MANUAL)
        assert call["bypass_cooldown"] == (trigger is Trigger.OVERFLOW)
        assert call["focus"] == "db"


def test_run_outcomes_map_to_guard_updates():
    expected = {
        "compacted": CompactionOutcome.COMPACTED,
        "fallback": CompactionOutcome.FALLBACK,
        "aborted": CompactionOutcome.ABORTED,
        "raises": CompactionOutcome.ABORTED,
        "grew": CompactionOutcome.GREW,
        "nothing": CompactionOutcome.NOTHING,
    }
    for mode, outcome in expected.items():
        session = CompactionSession(_policy())
        session.guard_snapshot = GuardSnapshot(ineffective_count=1, structural_no_op_backoff_until=50.0)
        report = session.run(_rows(8), trigger=Trigger.PRE_API, engine=ScriptedEngine(mode),
                             now_monotonic=10.0, now_wall=10.0)
        assert report.outcome is outcome, mode
        snap = session.guard_snapshot
        if outcome is CompactionOutcome.COMPACTED:
            assert snap == GuardSnapshot()
        elif outcome is CompactionOutcome.FALLBACK:
            assert snap == GuardSnapshot(summary_failure_cooldown_until=10.0 + SUMMARY_FAILURE_COOLDOWN_SECONDS)
        elif outcome is CompactionOutcome.ABORTED:
            assert snap.summary_failure_cooldown_until == 10.0 + SUMMARY_FAILURE_COOLDOWN_SECONDS
            assert snap.ineffective_count == 1
        else:
            assert snap.ineffective_count == 2 and is_tripped(snap.ineffective_count)


def test_plugin_context_engine_runs_through_the_same_adapter():
    session = CompactionSession(_policy())
    report = session.run(_rows(6), trigger=Trigger.PRE_API, engine=ContextEngineAdapter(TailEngine(), count_tokens=_chars),
                         now_monotonic=1.0, now_wall=1.0)
    assert report.outcome is CompactionOutcome.COMPACTED
    assert report.after_rows == 2 and session.compaction_count == 1


def test_default_compressor_runs_through_the_same_adapter():
    from agent.compaction.context_compressor import ContextCompressor

    comp = ContextCompressor(model="test-model", config_context_length=128_000, quiet_mode=True)
    session = CompactionSession(comp.policy)
    rows = _rows(3)  # too few rows: the default engine makes a structural no-op
    report = session.run(rows, trigger=Trigger.MANUAL, engine=ContextEngineAdapter(comp, count_tokens=_chars),
                         now_monotonic=1.0, now_wall=1.0)
    assert report.outcome is CompactionOutcome.NOTHING
    assert report.messages == rows and session.guard_snapshot.ineffective_count == 1


def test_lazy_package_import_keeps_heavy_engines_unloaded():
    code = (
        "import sys; "
        "from agent.compaction import CompactionSession, CompactionOutcome, CompactionReport, CompactionPolicy; "
        "import agent.compaction.session; "
        "assert 'agent.compaction.context_compressor' not in sys.modules; "
        "assert 'agent.compaction.conversation_compression' not in sys.modules; "
        "s = CompactionSession(CompactionPolicy.from_config(None)); s.reset(); "
        "assert CompactionOutcome.COMPACTED == 'compacted'; "
        "assert 'agent.compaction.context_compressor' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# -- state machine ---------------------------------------------------------------------------


class SessionMachine(RuleBasedStateMachine):
    """Arbitrary sequences of every entry point against a real ``CompactionSession``."""

    def __init__(self) -> None:
        super().__init__()
        self.initial = _policy(400_000)
        self.session = CompactionSession(self.initial)
        self.mono = 100.0
        self.wall = 1_000.0
        self.last: GuardDecision | None = None
        self.last_kind = ""
        self.expected_count = 0
        self.rows = _rows(10)

    @rule(dt=st.floats(min_value=0.0, max_value=900.0, allow_nan=False))
    def tick(self, dt: float) -> None:
        self.mono += dt
        self.wall += dt
        self.last = None

    @rule(tokens=st.integers(min_value=0, max_value=2_000_000))
    def before_request(self, tokens: int) -> None:
        self.last = self.session.before_request(tokens, now_monotonic=self.mono, now_wall=self.wall)
        self.last_kind = "pre_api"
        if tokens < self.session.policy.threshold:
            assert self.last.reason == "below_threshold"

    @rule(stated=st.one_of(st.none(), st.integers(min_value=1024, max_value=2_000_000)))
    def on_overflow(self, stated: int | None) -> None:
        before = self.session.policy.context_length
        msg = "prompt is too long" if stated is None else f"maximum context length is {stated} tokens"
        policy, self.last = self.session.on_overflow(msg, 10**7, now_monotonic=self.mono, now_wall=self.wall)
        self.last_kind = "overflow"
        assert policy.context_length <= before
        if stated is not None:
            assert policy.context_length == min(before, stated)

    @rule(count=st.integers(min_value=0, max_value=12))
    def manual(self, count: int) -> None:
        self.last = self.session.manual_check(count)
        self.last_kind = "manual"
        assert self.session.guard_snapshot == GuardSnapshot()
        assert self.last.allow == (count >= 4)

    @rule(mode=st.sampled_from(_MODES), trigger=_TRIGGERS)
    def run(self, mode: str, trigger: Trigger) -> None:
        strikes = self.session.guard_snapshot.ineffective_count
        report = self.session.run(self.rows, trigger=trigger, engine=ScriptedEngine(mode),
                                  now_monotonic=self.mono, now_wall=self.wall)
        self.last = None
        snap = self.session.guard_snapshot
        if report.changed:
            self.expected_count += 1
            assert snap.ineffective_count == 0 and snap.structural_no_op_backoff_until == 0.0
        if report.outcome is CompactionOutcome.COMPACTED:
            assert snap == GuardSnapshot()
        elif report.outcome in (CompactionOutcome.FALLBACK, CompactionOutcome.ABORTED):
            assert snap.summary_failure_cooldown_until == self.mono + SUMMARY_FAILURE_COOLDOWN_SECONDS
            # The elective path is now blocked; overflow recovery is not held by the cooldown.
            assert not self.session.before_request(10**7, now_monotonic=self.mono, now_wall=self.wall).allow
        else:
            assert snap.ineffective_count == strikes + 1

    @precondition(lambda self: self.session.compaction_count > 0 or self.session.guard_snapshot != GuardSnapshot())
    @rule()
    def reset(self) -> None:
        self.session.reset()
        self.expected_count = 0
        self.last = None
        assert _is_clean(self.session)
        assert self.session.policy is self.initial

    @invariant()
    def counters_track_model(self) -> None:
        assert self.session.compaction_count == self.expected_count
        assert self.session.policy.context_length <= self.initial.context_length
        assert self.session.last_prompt_tokens >= 0

    @invariant()
    def decisions_are_self_consistent(self) -> None:
        d = self.last
        if d is None:
            return
        assert d.allow == (d.reason is None)
        if self.last_kind == "overflow":
            assert d.reason is None or not d.reason.startswith("cooldown:")
        if d.allow and self.last_kind != "manual":
            assert not is_tripped(self.session.guard_snapshot.ineffective_count)
            assert self.session.guard_snapshot.anti_thrash_recovery_deadline == 0.0
        if d.reason == "ineffective":
            assert self.session.guard_snapshot.anti_thrash_recovery_deadline > 0.0


TestSessionMachine = SessionMachine.TestCase
TestSessionMachine.settings = settings(max_examples=150, stateful_step_count=40, deadline=None)
