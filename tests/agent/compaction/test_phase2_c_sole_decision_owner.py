"""Phase 2 PR-C: ``CompactionSession`` is the sole live decision owner for automatic compaction.

Zero mocks and no source reading: real ``CompactionSession`` / ``ContextCompressor`` / ``AIAgent`` objects, real
turn bookkeeping (``CompactionTurnState``) and the real overflow recovery and pre-API gate. The only seams are
the ones a test must own: the inline compaction sink (a recorder that never reaches a network) and a closed
loopback port the agent never actually calls.

Properties:

* ``before_request``: threshold first, then the host holds, then the latches, read once. A provider-proven
  overflow ignores every elective hold but honours the attempt budget and a summary cooldown; the engine's
  reading is taken at most once and only when the latches decide.
* ``on_overflow`` never grows the window, clamps to the smaller of the stated limits, and reports
  ``disabled`` whenever the agent turned compaction off.
* ``overflow_needs_pass`` is the threshold alone: it reads no latch and mutates nothing.
* The 400 overflow handler acts on the verdict: a disabled agent ends ``compaction_disabled`` and runs no pass;
  a fatal breaker ends exhausted and runs no pass; an admitted verdict runs exactly one pass.
* The long-context tier 429 is clamped through the session (never above the tier limit, never grown).
* A state machine over the agent's ``CompactionTurnState``: the overflow-deferral streak lives there, under the
  session stamp, and matches an independent reference across deferrals, progress and session switches.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from agent.compaction.decision import OVERFLOW_DEFERRAL_CAP
from agent.compaction.guard import GuardSnapshot, Trigger
from agent.compaction.policy import CompactionPolicy
from agent.compaction.session import CompactionSession
from agent.compaction.turn.admission import ATTEMPTS_EXHAUSTED, RequestFacts, is_latch_block

_SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_AGENT_SETTINGS = settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_NOW = 1_000_000.0
_WALL = 1_700_000_000.0


def _session(window: int, threshold: int, *, enabled: bool = True) -> CompactionSession:
    from dataclasses import replace

    policy = replace(CompactionPolicy.from_config(None, window), threshold=threshold, enabled=enabled)
    return CompactionSession(policy)


_FACTS = st.builds(
    RequestFacts,
    attempts_remaining=st.one_of(st.none(), st.integers(-2, 4)),
    cooldown=st.one_of(st.none(), st.just("cooldown:120")),
    review_fork_pending=st.booleans(),
    preflight_blocked=st.booleans(),
    defer_to_real_usage=st.booleans(),
    awaiting_real_usage=st.booleans(),
    host_owns_compaction=st.booleans(),
    turn_guard_paused=st.booleans(),
)
_ADMISSIONS = st.sampled_from([
    (True, None), (False, None), (False, "cooldown:30"), (False, "structural_backoff:60"), (False, "ineffective"),
    (False, "rapid_refill"), (False, "unread_rows"),
])
_ELECTIVE_HOLDS = ("review_fork_pending", "preflight_blocked", "defer_to_real_usage", "awaiting_real_usage",
                   "host_owns_compaction", "turn_guard_paused")


class _Reading:
    """A counted engine reading: how many times the session asked for it."""

    def __init__(self, value: tuple[bool, str | None]) -> None:
        self.value, self.calls = value, 0

    def __call__(self) -> tuple[bool, str | None]:
        self.calls += 1
        return self.value


# -- before_request: one owner, one read ------------------------------------------------------------------


@_SETTINGS
@given(window=st.integers(10_000, 400_000), share=st.floats(0.1, 0.95), tokens=st.integers(0, 600_000),
       overflow=st.booleans(), enabled=st.booleans(), facts=_FACTS, reading=_ADMISSIONS)
@example(window=100_000, share=0.5, tokens=60_000, overflow=True, enabled=True,
         facts=RequestFacts(attempts_remaining=2, turn_guard_paused=True, defer_to_real_usage=True),
         reading=(True, None))
def test_before_request_decides_threshold_then_holds_then_one_latch_read(
    window: int, share: float, tokens: int, overflow: bool, enabled: bool, facts: RequestFacts,
    reading: tuple[bool, str | None],
) -> None:
    threshold = int(window * share)
    session = _session(window, threshold, enabled=enabled)
    admission = _Reading(reading)
    decision = session.before_request(
        tokens, now_monotonic=_NOW, now_wall=_WALL, trigger=Trigger.OVERFLOW if overflow else Trigger.PRE_API,
        admission=admission, facts=facts,
    )
    assert admission.calls <= 1
    if not enabled:
        assert decision.reason == "disabled" and not decision.allow and admission.calls == 0
        return
    if overflow and tokens < threshold:
        # The overflow re-check is the session's post-truncation measure; an elective request with an engine
        # reading is measured by the engine's own trigger (the reading below).
        assert decision.reason == "below_threshold" and not decision.allow and admission.calls == 0
        return
    attempts_spent = facts.attempts_remaining is not None and facts.attempts_remaining <= 0
    elective_hold = not overflow and any(getattr(facts, name) for name in _ELECTIVE_HOLDS)
    if attempts_spent or facts.cooldown or elective_hold:
        assert not decision.allow and admission.calls == 0, decision
        applicable = {ATTEMPTS_EXHAUSTED} if attempts_spent else set()
        if facts.cooldown:
            applicable.add(facts.cooldown)
        if overflow:
            # The overflow re-check names the cooldown first (it lapses on its own: a deferral, never fatal).
            assert decision.reason == (facts.cooldown or ATTEMPTS_EXHAUSTED)
        else:
            assert decision.reason in applicable or decision.reason in {
                "review_fork_pending", "insufficient_progress", "defer_to_real_usage", "awaiting_real_usage",
                "host_owns_compaction", "turn_guard_paused"}
        # Only an armed latch reads as "compression blocked"; a host hold never does.
        assert is_latch_block(decision) is (decision.reason == facts.cooldown)
        return
    assert admission.calls == 1
    assert decision.allow is reading[0]
    if not reading[0]:
        assert decision.reason == (reading[1] or "below_threshold")
        assert is_latch_block(decision) is bool(reading[1])


@_SETTINGS
@given(window=st.integers(10_000, 400_000), share=st.floats(0.1, 0.95), extra=st.integers(0, 100_000), facts=_FACTS)
def test_an_overflow_recheck_ignores_every_elective_hold(window: int, share: float, extra: int, facts: RequestFacts) -> None:
    """The provider already refused the request: a noisy estimate, a paused guard, a progress latch, a pending
    review fork, an awaited real count or a host-owned route never hold its recovery back."""
    from dataclasses import replace

    threshold = int(window * share)
    tokens = threshold + extra
    session = _session(window, threshold)
    only_overflow_facts = replace(facts, **dict.fromkeys(_ELECTIVE_HOLDS, False))
    held = session.before_request(tokens, now_monotonic=_NOW, now_wall=_WALL, trigger=Trigger.OVERFLOW,
                                  admission=(True, None), facts=facts)
    bare = _session(window, threshold).before_request(tokens, now_monotonic=_NOW, now_wall=_WALL,
                                                       trigger=Trigger.OVERFLOW, admission=(True, None),
                                                       facts=only_overflow_facts)
    assert (held.allow, held.reason) == (bare.allow, bare.reason)


@_SETTINGS
@given(window=st.integers(10_000, 400_000), share=st.floats(0.1, 0.95), tokens=st.integers(0, 600_000),
       cooldown=st.booleans(), backoff=st.booleans())
def test_without_an_engine_reading_the_session_reads_its_own_latches_by_trigger_class(
    window: int, share: float, tokens: int, cooldown: bool, backoff: bool,
) -> None:
    """No engine reading handed in: the session reads ``guard_snapshot`` once. Overflow skips the elective
    summary cooldown, never the structural backoff; elective honours both."""
    threshold = int(window * share)
    snap = GuardSnapshot(
        summary_failure_cooldown_until=_NOW + 300 if cooldown else 0.0,
        structural_no_op_backoff_until=_NOW + 300 if backoff else 0.0,
    )
    for overflow in (False, True):
        session = _session(window, threshold)
        session.guard_snapshot = snap
        decision = session.before_request(tokens, now_monotonic=_NOW, now_wall=_WALL,
                                          trigger=Trigger.OVERFLOW if overflow else Trigger.PRE_API)
        if tokens < threshold:
            assert decision.reason == "below_threshold"
            continue
        blocked = backoff or (cooldown and not overflow)
        assert decision.allow is not blocked, (overflow, decision)
        if blocked:
            assert is_latch_block(decision)


# -- on_overflow: clamp never grows, disabled always reads disabled ---------------------------------------


_STATED = st.one_of(st.none(), st.integers(1_024, 2_000_000))  # the parser's sanity band starts at 1,024


@_SETTINGS
@given(window=st.integers(10_000, 1_000_000), in_error=_STATED, stated=_STATED, enabled=st.booleans(),
       tokens=st.integers(0, 2_000_000))
@example(window=1_000_000, in_error=None, stated=200_000, enabled=True, tokens=900_000)
def test_on_overflow_clamps_to_the_smallest_stated_window_and_never_grows(
    window: int, in_error: int | None, stated: int | None, enabled: bool, tokens: int,
) -> None:
    session = _session(window, window // 2, enabled=enabled)
    error = f"This model's maximum context length is {in_error} tokens." if in_error is not None else "context exceeded"
    policy, decision = session.on_overflow(error, tokens, now_monotonic=_NOW, now_wall=_WALL, stated_window=stated)
    expected = min([window, *(w for w in (in_error, stated) if w is not None)])
    assert policy.context_length == expected <= window
    assert policy.threshold <= policy.context_length
    assert (decision.reason == "disabled") is (not enabled)
    if enabled:
        assert decision.allow  # a fresh session has no latch armed


@_SETTINGS
@given(window=st.integers(10_000, 400_000), share=st.floats(0.1, 0.95), tokens=st.integers(0, 600_000),
       strikes=st.integers(0, 3), backoff=st.booleans(), enabled=st.booleans())
@example(window=100_000, share=0.5, tokens=50_000, strikes=2, backoff=True, enabled=True)
def test_the_overflow_recheck_is_the_threshold_alone_and_touches_no_latch(
    window: int, share: float, tokens: int, strikes: int, backoff: bool, enabled: bool,
) -> None:
    threshold = int(window * share)
    session = _session(window, threshold, enabled=enabled)
    snap = GuardSnapshot(ineffective_count=strikes, structural_no_op_backoff_until=_NOW + 60 if backoff else 0.0)
    session.guard_snapshot = snap
    assert session.overflow_needs_pass(tokens) is (tokens >= threshold)
    assert session.guard_snapshot == snap


# -- a real agent ------------------------------------------------------------------------------------------


def _messages(n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [{"role": "system", "content": "You are helpful."}]
    for i in range(n):
        rows.append({"role": "user" if i % 2 == 0 else "assistant",
                     "content": f"history-{i}-" + "alpha beta gamma delta " * 30, "message_uid": f"uid-{i}"})
    return rows


@pytest.fixture
def real_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("compression:\n  enabled: true\n", encoding="utf-8")
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key-1234567890", base_url="https://models.example.test/v1", model="test-model",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
    )
    agent.save_trajectories = False
    return agent


def _switch_session(agent: Any, session_id: str) -> None:
    agent.session_id = session_id
    agent._session_reset_epoch = int(vars(agent).get("_session_reset_epoch", 0) or 0) + 1


def _overflow_400(agent: Any, error_text: str, request_tokens: int) -> Any:
    from agent.error_classifier import classify_api_error
    from agent.turn_overflow import recover_from_overflow
    from agent.turn_retry_state import TurnRetryState

    error = RuntimeError(error_text)
    cc = agent.context_compressor
    classified = classify_api_error(error, provider=agent.provider, model=agent.model, approx_tokens=request_tokens,
                                    context_length=cc.context_length, num_messages=31, base_url=agent.base_url)
    rows = _messages(30)
    return recover_from_overflow(
        agent, error, classified, TurnRetryState(), status_code=400, error_msg=error_text,
        wrapped_output_cap_budget=None, messages=rows, api_messages=rows, system_message="sys",
        active_system_prompt="sys", conversation_history=list(rows), approx_tokens=request_tokens,
        compression_attempts=0, max_compression_attempts=3, api_call_count=2, effective_task_id="t",
    )


def test_the_overflow_handler_acts_on_the_session_verdict(real_agent: Any) -> None:
    """The 400 handler asks ``on_overflow`` first and acts on it: compaction off ends ``compaction_disabled``,
    an armed structural backoff (a latch overflow recovery never bypasses) ends the turn without a pass, and
    an admitted verdict spends exactly one. (The ineffective breaker is not a refusal here: overflow recovery
    takes its probation probe.)"""
    agent = real_agent
    cc = agent.context_compressor
    passes: list[str] = []

    def compact(messages: Any, system: Any, **kwargs: Any) -> tuple[Any, Any]:
        passes.append(kwargs.get("trigger", ""))
        return messages[:3], system

    agent._compress_context = compact
    sessions = iter(range(10**6))

    @_AGENT_SETTINGS
    @given(state=st.sampled_from(["admitted", "disabled", "backoff", "breaker_probe"]),
           window=st.integers(64_000, 200_000))
    @example(state="backoff", window=64_000)
    @example(state="breaker_probe", window=64_000)
    @example(state="disabled", window=64_000)
    def check(state: str, window: int) -> None:
        _switch_session(agent, f"verdict-{next(sessions)}")
        cc._session_id = agent.session_id
        cc.update_model(agent.model, window, base_url=agent.base_url, provider=agent.provider)
        agent.compression_enabled = state != "disabled"
        cc._ineffective_compression_count = 2 if state == "breaker_probe" else 0
        cc._anti_thrash_recovery_deadline = time.time() + 3_600 if state == "breaker_probe" else 0.0
        cc._structural_no_op_backoff_until = time.monotonic() + 3_600 if state == "backoff" else 0.0
        passes.clear()
        verdict = _overflow_400(agent, "Request rejected: context length exceeded.", window + 1)
        result = verdict.result or {}
        if state == "disabled":
            assert agent.compaction_session.policy.enabled is False
            assert verdict.action == "return" and result.get("compaction_disabled") is True, result
            assert passes == []
        elif state == "backoff":
            assert verdict.action == "return", (verdict.action, result)
            assert result.get("failed") is True or result.get("compression_deferred") is True, result
            assert passes == [], "a pass ran although the verdict refused recovery"
        else:
            assert passes == ["overflow"], (verdict.action, result)

    try:
        check()
    finally:
        agent.compression_enabled = True
        cc._ineffective_compression_count = 0
        cc._structural_no_op_backoff_until = 0.0


def test_the_long_context_tier_is_clamped_through_the_session(real_agent: Any) -> None:
    """The tier 429 lands on ``on_overflow(stated_window=200000)``: the engine adopts the session's clamp,
    never above the tier limit and never larger than the window it had."""
    from agent.compaction.turn.admission import decision_session
    from agent.turn_overflow import _LONG_CONTEXT_TIER_CAP, _cap_long_context_tier

    agent = real_agent
    cc = agent.context_compressor

    @_AGENT_SETTINGS
    @given(window=st.integers(32_000, 1_000_000))
    @example(window=1_000_000)
    @example(window=_LONG_CONTEXT_TIER_CAP)
    def check(window: int) -> None:
        cc.update_model(agent.model, window, base_url=agent.base_url, provider=agent.provider)
        old, verdict = _cap_long_context_tier(agent, "Extra usage is required for long context requests", window)
        assert old == window
        assert cc.context_length == min(window, _LONG_CONTEXT_TIER_CAP)
        assert decision_session(agent).policy.context_length == cc.context_length
        assert verdict.allow

    check()


def test_turn_sites_only_need_the_session_api_an_older_process_already_holds(
    real_agent: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rolling update: a process that outlived ``hermes update`` holds the older ``CompactionSession`` (no
    ``admission``/``facts`` keywords, no ``overflow_needs_pass``) and loads the newer turn modules on its first
    turn. Every turn site decides through the brand-new leaf, so stripping the new session surface changes
    nothing: the pre-API gate, the overflow handler and the tier clamp all still decide."""
    from agent.compaction.turn.preflight_flow import (
        TurnCompactionGuard, overflow_noop_deferral_reason, run_preflight_gate,
    )
    from agent.turn_overflow import _cap_long_context_tier

    def _new_surface(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("a turn site called a CompactionSession method an older process does not have")

    for name in ("before_request", "on_overflow", "overflow_needs_pass"):
        monkeypatch.setattr(CompactionSession, name, _new_surface)
    agent = real_agent
    cc = agent.context_compressor
    passes: list[str] = []

    def compact(messages: Any, system: Any, **kwargs: Any) -> tuple[Any, Any]:
        passes.append(kwargs.get("trigger", ""))
        return messages[:3], system

    agent._compress_context = compact
    window = cc.context_length
    rows = _messages(30)
    gate = run_preflight_gate(
        agent, request_pressure_tokens=window + 1, _moa_prepared_request=None, pending_moa_prepared_request=None,
        messages=rows, system_message="sys", user_message="ask", active_system_prompt="sys",
        conversation_history=list(rows), api_call_count=1, compression_attempts=0, max_compression_attempts=3,
        effective_task_id="t", final_response=None, failed=False, _turn_exit_reason=None,
        _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=True, _last_preflight_pressure=None,
        turn_compaction_guard=TurnCompactionGuard(),
    )
    assert gate.action == "continue" and passes == ["pre_api"], (gate.action, passes)
    passes.clear()
    verdict = _overflow_400(agent, "Request rejected: context length exceeded.", window + 1)
    assert passes == ["overflow"], (verdict.action, verdict.result)
    _switch_session(agent, "skew-streak")
    assert overflow_noop_deferral_reason(agent, window + 1, "unread_rows") == "transient_block"
    old, tier = _cap_long_context_tier(agent, "Extra usage is required for long context requests", window)
    assert old >= cc.context_length and tier.allow


# -- review follow-ups: single capabilities, not whole roles -----------------------------------------------


def test_a_skipped_pass_keeps_the_cli_agents_cached_prompt(real_agent: Any) -> None:
    """A timed-out or refused pass commits nothing, so the prompt stays byte-stable: an ordinary CLI agent
    (no gateway session fields) gets its cached prompt back, never a rebuild."""
    from agent.compaction.turn.runtime_bridge import _timeout_fallback_prompt

    real_agent._cached_system_prompt = "FROZEN PROMPT (built yesterday)"
    assert _timeout_fallback_prompt(real_agent, "raw system") == "FROZEN PROMPT (built yesterday)"


def test_the_separate_session_list_receives_persisted_marks(real_agent: Any) -> None:
    """Adoption can leave ``_session_messages`` apart from ``messages``: both lists get the saved marker, so
    the next flush never queues an already-written row again (an ordinary CLI agent included)."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from agent.compaction.turn.runtime_bridge import _mirror_result_onto_live_lists

    row = {"role": "user", "content": "keep once", "timestamp": 123}
    real_agent._session_messages = [row.copy()]
    adopted = [row.copy()]
    _mirror_result_onto_live_lists(real_agent, ([{**row, _DB_PERSISTED_MARKER: True}], "sys"), adopted,
                                   direct_path=False)
    assert adopted[0].get(_DB_PERSISTED_MARKER) is True
    assert real_agent._session_messages[0].get(_DB_PERSISTED_MARKER) is True


class _BareEngine:
    """An engine outside the ``ContextEngine`` contract: a window, a trigger, ``should_compress``."""

    def __init__(self, context_length: int, threshold_tokens: int) -> None:
        self.context_length, self.threshold_tokens = context_length, threshold_tokens

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False


class _ReadOnlyTriggerEngine(_BareEngine):
    """A hosted engine whose trigger refuses the write that would lower it."""

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "threshold_tokens" and "threshold_tokens" in vars(self):
            raise RuntimeError("hosted engine refused the write")
        object.__setattr__(self, name, value)


def _plugin_engines() -> st.SearchStrategy[Any]:
    from agent.context_engine.contract import ContextEngine

    class Plugin(ContextEngine):
        name = "plugin"

        def __init__(self, context_length: int, threshold_tokens: int) -> None:
            self.context_length, self.threshold_tokens = context_length, threshold_tokens
            self.last_prompt_tokens = self.last_completion_tokens = self.last_total_tokens = self.compression_count = 0

        def update_from_response(self, usage: dict[str, Any]) -> None:
            pass

        def should_compress(self, prompt_tokens: int | None = None) -> bool:
            return False

        def compress(self, messages: Any, current_tokens: Any = None, focus_topic: Any = None, force: bool = False,
                     memory_context: str = "") -> Any:
            return messages

    return st.sampled_from([Plugin, _BareEngine, _ReadOnlyTriggerEngine])


@_SETTINGS
@given(kind=_plugin_engines(), window=st.integers(8_192, 400_000), share=st.one_of(st.just(0.0), st.floats(0.1, 3.0)),
       tokens=st.integers(0, 1_000_000))
@example(kind=_ReadOnlyTriggerEngine, window=8_192, share=2.0, tokens=9_000)
@example(kind=_BareEngine, window=8_192, share=0.0, tokens=6_500)
def test_the_overflow_recheck_uses_the_route_plans_trigger_for_plugin_engines(
    kind: Any, window: int, share: float, tokens: int,
) -> None:
    """A plugin trigger of ``0`` stays "always due" and one above the window is capped at it, exactly as the
    route plan reads them: a request the provider already rejected is never waved through."""
    from types import SimpleNamespace

    from agent.compaction.route_plan import route_plan_for_agent
    from agent.compaction.turn.admission import decision_session, overflow_needs_pass

    from agent.context_engine.contract import ContextEngine

    engine = kind(window, int(window * share))
    host = SimpleNamespace(context_compressor=engine, compression_enabled=True, api_mode="")
    session = decision_session(host)
    threshold = session.policy.threshold
    assert session.policy.context_length == window  # the declared window, never a clamp to 0
    if int(window * share) == 0:
        assert threshold == 0  # always due
    else:
        assert 0 < threshold <= window
    if isinstance(engine, ContextEngine):
        assert threshold == route_plan_for_agent(host).threshold_tokens
    assert overflow_needs_pass(session, tokens) is (tokens >= threshold)


def test_optional_engine_hooks_are_checked_one_by_one(real_agent: Any) -> None:
    """A built-in subclass whose ``should_compress_info`` lacks ``ignore_cooldown`` is asked by signature (no
    ``TypeError``), an engine outside the contract still names its block reason, and a summary-server abort
    on an engine that only publishes the flags still reads as one."""
    from types import SimpleNamespace

    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.turn.admission import EngineAdmission
    from agent.turn_overflow import _summary_server_failure_aborted

    cc = real_agent.context_compressor

    class NarrowInfo(type(cc)):  # type: ignore[misc]
        """A built-in subclass with its own narrower admission (no ``ignore_cooldown`` anywhere)."""

        def should_compress_info(self, prompt_tokens: int | None = None) -> tuple[bool, str | None]:  # type: ignore[override]
            return True, None

        def should_compress(self, prompt_tokens: int | None = None) -> bool:  # type: ignore[override]
            return True

    narrow = object.__new__(NarrowInfo)
    narrow.__dict__.update(vars(cc))
    assert isinstance(narrow, ContextCompressor)
    assert EngineAdmission(narrow, 10**6, overflow=True)() == (True, None)

    class Reasoned(_BareEngine):
        def should_compress_info(self, prompt_tokens: int | None = None) -> tuple[bool, str | None]:
            return False, "structural_backoff:60"

    assert EngineAdmission(Reasoned(100_000, 50_000), 60_000, overflow=False)() == (False, "structural_backoff:60")

    flags = SimpleNamespace(_last_compress_aborted=True, _last_summary_server_failure=True,
                            _last_compression_telemetry={"attempt_id": "a1", "failure_class": "summary_server_failure"})
    host = SimpleNamespace(context_compressor=flags, _compression_attempt_id="a1")
    assert _summary_server_failure_aborted(host, correlated_only=True) is True


def test_a_disabled_agent_never_spends_the_breaker_probe(real_agent: Any) -> None:
    """The overflow latch reading is lazy: with compaction off the verdict is ``disabled`` and the engine's
    breaker (whose overflow read would spend its probation probe) is never touched."""
    from agent.compaction.turn.admission import decision_session, overflow_latch_admission, overflow_verdict

    cc = real_agent.context_compressor
    cc._ineffective_compression_count = 2
    cc._anti_thrash_recovery_deadline = time.time() + 3_600
    real_agent.compression_enabled = False
    try:
        _, verdict = overflow_verdict(decision_session(real_agent), "context exceeded", 10**6,
                                      now_monotonic=time.monotonic(), now_wall=time.time(),
                                      admission=overflow_latch_admission(cc))
        assert verdict.reason == "disabled"
        assert cc._ineffective_compression_count == 2
    finally:
        real_agent.compression_enabled = True
        cc._ineffective_compression_count = 0
        cc._anti_thrash_recovery_deadline = 0.0


def test_consecutive_storage_deferrals_count_up_to_the_cap(real_agent: Any) -> None:
    """Each storage-blocked overflow in a row extends the streak; the one past the cap is no longer deferred."""
    from agent.compaction.turn.admission import compaction_turn_state, session_stamp
    from agent.compaction.turn.preflight_flow import overflow_noop_deferral_reason

    _switch_session(real_agent, "storage-streak")
    window = int(real_agent.context_compressor.context_length)
    for n in range(1, OVERFLOW_DEFERRAL_CAP + 1):
        assert overflow_noop_deferral_reason(real_agent, window + 1, "unread_rows") == "transient_block"
        assert compaction_turn_state(real_agent).deferral_streak(session_stamp(real_agent)) == n
    assert overflow_noop_deferral_reason(real_agent, window + 1, "unread_rows") is None


# -- the turn bookkeeping lives on CompactionTurnState ----------------------------------------------------


class TurnStateMachine(RuleBasedStateMachine):
    """The overflow-deferral streak is the agent's ``CompactionTurnState``, keyed by the session stamp. A
    reference run (independent of the code) predicts every verdict ``overflow_noop_deferral_reason`` gives."""

    def __init__(self) -> None:
        super().__init__()
        self.agent: Any = None
        self.ref: dict[tuple[str, int], int] = {}
        self.stamp: tuple[str, int] = ("", 0)
        self.serial = 0

    @initialize()
    def setup(self) -> None:
        self.agent = _MACHINE_AGENT[0]
        self.serial += 1
        _switch_session(self.agent, f"machine-{id(self)}-{self.serial}")
        self.stamp = (self.agent.session_id, self.agent._session_reset_epoch)
        self.ref = {}

    def _window(self) -> int:
        return int(self.agent.context_compressor.context_length)

    @rule()
    def unread_rows_overflow(self) -> None:
        from agent.compaction.turn.preflight_flow import overflow_noop_deferral_reason

        run = self.ref.get(self.stamp, 0)
        reason = overflow_noop_deferral_reason(self.agent, self._window() + 1, "unread_rows")
        if run >= OVERFLOW_DEFERRAL_CAP:
            assert reason is None
        else:
            assert reason == "transient_block"
            self.ref = {self.stamp: run + 1}

    @rule()
    def lock_wait(self) -> None:
        from agent.compaction.turn.preflight_flow import overflow_noop_deferral_reason

        assert overflow_noop_deferral_reason(self.agent, self._window() + 1, "lock") == "lock"
        self.ref = {self.stamp: 0}

    @rule()
    def progress(self) -> None:
        from agent.compaction.turn.preflight_flow import note_overflow_progress

        note_overflow_progress(self.agent)
        self.ref = {}

    @rule(back=st.booleans())
    def switch(self, back: bool) -> None:
        old = self.stamp
        _switch_session(self.agent, old[0] if back else f"{old[0]}-x")
        self.stamp = (self.agent.session_id, self.agent._session_reset_epoch)

    @invariant()
    def streak_is_owned_by_turn_state(self) -> None:
        if self.agent is None:
            return
        from agent.compaction.turn.preflight_flow import _overflow_deferral_streak
        from agent.compaction.turn.admission import compaction_turn_state

        state = compaction_turn_state(self.agent)
        assert vars(self.agent).get("compaction_state") is state
        assert _overflow_deferral_streak(self.agent) == state.deferral_streak(self.stamp) == self.ref.get(self.stamp, 0)
        assert "_overflow_deferral_streak" not in vars(self.agent)


_MACHINE_AGENT: list[Any] = [None]


def test_turn_state_machine(real_agent: Any) -> None:
    _MACHINE_AGENT[0] = real_agent
    try:
        TurnStateMachine.TestCase.settings = settings(
            max_examples=25, stateful_step_count=20, deadline=None, suppress_health_check=[HealthCheck.too_slow],
        )
        TurnStateMachine.TestCase().runTest()
    finally:
        _MACHINE_AGENT[0] = None
