"""Sole admission before spend: one verdict owner decides, and no paid compaction work starts before it.

Zero mocks: real ``ContextCompressor``, ``CompactionSession``, ``PreparedCompaction`` and ``AIAgent`` objects.
The only seams are the ones a test must own: the inline compaction sink and the summary call (recorders that
never reach a network), and a stepping monotonic clock that lets a latch lapse between two reads.

Schedules covered, each checked against the real consumer:

* a post-tool jump over the threshold on a warm cache compacts inline and starts no background pass (sending
  the whole history while a pass runs costs more on every warm cache, and nothing bounds that spend);
* a provider overflow whose rebuilt request fits the window is sent even while the summary cooldown holds;
  one that still does not fit defers without buying a summary call;
* the bounded run of ``unread_rows`` overflow deferrals belongs to one session, survives a pass that committed
  nothing, and restarts at a committed pass, an answered request or a session boundary;
* a latch that lapses between "is it blocked?" and "why?" never reads as an unrecognised (fatal) block.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from agent.compaction.decision import (
    OVERFLOW_DEFERRAL_CAP,
    CompactionGuard,
    CompactionSnapshot,
    evaluate_compaction_decision,
)

_SETTINGS = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_CONSUMER_SETTINGS = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_AGENT_SETTINGS = settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_TOKENS = st.integers(min_value=0, max_value=2_000_000)


# -- the evaluator: a deferral never starts paid work ----------------------------------------------------


@st.composite
def _snapshots(draw: Any) -> CompactionSnapshot:
    return CompactionSnapshot(
        prompt_tokens=draw(_TOKENS), threshold_tokens=draw(_TOKENS), context_window=draw(_TOKENS),
        strategy=draw(st.sampled_from(["sync", "prepared", "native"])), prepared_enabled=draw(st.booleans()),
        lock_held=draw(st.booleans()), turn_fits_window=draw(st.booleans()),
        has_pending_prepared=draw(st.booleans()), is_overflow=draw(st.booleans()),
        new_messages_since_last_compaction=draw(st.integers(0, 50)),
        post_truncation_tokens=draw(st.one_of(st.none(), _TOKENS)),
    )


@_SETTINGS
@given(snapshot=_snapshots(), reason=st.one_of(st.none(), st.sampled_from(["cooldown:5", "unread_rows", "ineffective"])))
def test_waiting_on_a_background_pass_needs_one_already_pending(snapshot: CompactionSnapshot, reason: Any) -> None:
    """``prepare_bg`` (send now, let a background pass finish) is granted only for a pass already pending for
    this transcript, on a request that fits and that the provider has not rejected. With none pending the
    request is over its budget and compacts now: no verdict starts a pass in order to defer behind it."""
    decision = evaluate_compaction_decision(snapshot, CompactionGuard(block_reason=reason))
    if decision.action == "prepare_bg":
        assert snapshot.has_pending_prepared and snapshot.prepared_enabled
        assert snapshot.turn_fits_window and not snapshot.is_overflow
        assert decision.is_benign_deferral
    if not snapshot.has_pending_prepared:
        assert decision.action not in ("prepare_bg", "splice_prepared")


# -- a real agent ----------------------------------------------------------------------------------------


def _messages(n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [{"role": "system", "content": "You are helpful."}]
    for i in range(n):
        rows.append({
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"history-{i}-" + "alpha beta gamma delta " * 30,
            "message_uid": f"uid-{i}",
        })
    return rows


def _real_agent(home: Path) -> Any:
    """A real ``AIAgent`` with prepared compaction on, pointed at a closed loopback port (nothing is sent)."""
    (home / "config.yaml").write_text("compression:\n  enabled: true\n  prepare_ahead: true\n", encoding="utf-8")
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key-1234567890", base_url="http://127.0.0.1:9/v1", model="test-model", quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=[],
    )
    agent.save_trajectories = False
    return agent


@pytest.fixture
def real_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return _real_agent(home)


def _warm_cache(agent: Any, read_tokens: int) -> None:
    """Record a real cache event for the agent's current route that is guaranteed warm for an hour."""
    from agent.prompt_cache_clock import PROVEN, CacheEvent, _set_event, cache_certainly_warm, cache_window, context_witness

    session_id, generation, _count, route = context_witness(agent)
    now = time.time()
    _set_event(agent, CacheEvent(
        route=route, destination=route, route_class="test", requested_ttl="1h", sent_at=now, read_tokens=read_tokens,
        write_tokens=0, tier="1h", confidence=PROVEN, reason="test", guaranteed_until=now + 3_600,
        estimated_until=now + 3_600, session_id=session_id, generation=generation,
    ))
    assert cache_certainly_warm(cache_window(agent))


def test_post_tool_jump_on_a_warm_cache_compacts_inline_and_starts_no_pass(real_agent: Any) -> None:
    """A tool result jumped the request from below the preparation band to over the threshold; the last
    accepted prompt was almost all cache reads and the cache is certainly warm. Sending the whole history while
    a fresh background pass runs costs more than compacting now on every warm cache, and no fact bounds that
    spend: the turn compacts inline exactly once and no background summary is ever requested, whether that
    summary would have finished or failed at once (a pass started and then dropped is paid for twice)."""
    from agent.compaction.context_accounting import anchored_context_tokens, capture_usage_anchor
    from agent.compaction.modes.prepared import is_deferred_prepared_active, note_output_reserve
    from agent.compaction.turn.preflight_flow import TurnCompactionGuard, compress_after_tool_results
    from tests.waiting import wait_until

    agent, cc = real_agent, real_agent.context_compressor
    cc._session_id = agent.session_id
    summaries: list[str] = []
    release = threading.Event()
    fail_fast = [False]

    def summary(*_a: Any, **_kw: Any) -> str:
        summaries.append(threading.current_thread().name)
        if fail_fast[0]:
            raise RuntimeError("summary route unavailable")
        release.wait(5)
        return cc._with_summary_prefix("background summary")

    cc._generate_summary = summary
    inline: list[int] = []

    def compact_inline(messages: list[dict[str, Any]], system: Any, **_kw: Any) -> tuple[list[dict[str, Any]], Any]:
        inline.append(len(messages))
        return messages, system

    agent._compress_context = compact_inline
    note_output_reserve(agent, 1_024)

    @_AGENT_SETTINGS
    @given(history=st.integers(24, 40), read_share=st.floats(0.75, 1.0), tool_chars=st.integers(6_000, 9_000),
           fails=st.booleans())
    def check(history: int, read_share: float, tool_chars: int, fails: bool) -> None:
        inline.clear()
        summaries.clear()
        fail_fast[0] = fails
        agent._deferred_prepared_pass = None
        priced = _messages(history)
        prompt = 8_000
        anchor = capture_usage_anchor(prompt, 0, priced)
        call = {"id": "call-1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        messages = priced + [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call-1", "content": "x" * tool_chars},
        ]
        pressure = anchored_context_tokens(messages, anchor)
        assert pressure is not None
        agent._usage_anchor = anchor
        cc.last_prompt_tokens = prompt
        cc.context_length = pressure * 4
        cc.threshold_tokens = pressure - 50
        assert prompt < cc.threshold_tokens * (1 - 0.12)  # the last prompt sat below the preparation band
        read = min(prompt, max(int(prompt * read_share), -(-pressure * 3 // 4)))
        assert read * 4 >= pressure * 3  # cache reads cover three quarters of the next request
        agent._last_turn_usage = {"prompt_tokens": prompt, "cache_read_tokens": read}
        _warm_cache(agent, read)
        try:
            verdict = compress_after_tool_results(
                agent, messages=messages, system_message="sys", user_message="run tool", active_system_prompt="sys",
                conversation_history=list(messages), compression_attempts=0, max_compression_attempts=3,
                final_response=None, turn_exit_reason="", current_turn_user_idx=len(priced) - 1,
                effective_task_id="jump", turn_compaction_guard=TurnCompactionGuard(),
            )
            assert not is_deferred_prepared_active(agent), "the turn deferred behind a pass it started"
            assert inline == [len(messages)] and verdict.compression_attempts == 1
            assert summaries == [], "a background summary was requested before any verdict"
        finally:
            release.set()
            wait_until(lambda: cc.prepared_compaction._pending is None, what="background pass cleanup")
            release.clear()

    check()


def test_preflight_defer_without_a_running_pass_starts_nothing(real_agent: Any) -> None:
    """The preflight and post-tool deferral only joins a pass that is already running; it never launches one."""
    from agent.compaction.modes.prepared import defer_for_running_prepared, note_output_reserve

    agent, cc = real_agent, real_agent.context_compressor
    cc._session_id = agent.session_id
    started: list[str] = []
    cc._generate_summary = lambda *_a, **_kw: started.append("summary") or cc._with_summary_prefix("s")
    note_output_reserve(agent, 1_024)
    messages = _messages(30)

    @_AGENT_SETTINGS
    @given(over=st.integers(1, 5_000), read_share=st.floats(0.0, 1.0), warm=st.booleans())
    def check(over: int, read_share: float, warm: bool) -> None:
        cc.threshold_tokens = 8_000
        cc.context_length = 64_000
        cc.last_prompt_tokens = 8_000
        agent._last_turn_usage = {"prompt_tokens": 8_000, "cache_read_tokens": int(8_000 * read_share)}
        if warm:
            _warm_cache(agent, int(8_000 * read_share))
        assert defer_for_running_prepared(agent, messages, 8_000 + over) is False
        assert cc.prepared_compaction._pending is None
        assert started == []

    check()


# -- the pre-API overflow consumer -----------------------------------------------------------------------


def _real_compressor(window: int) -> Any:
    from agent.compaction.context_compressor import ContextCompressor

    return ContextCompressor(
        model="test-model", threshold_percent=0.5, protect_first_n=1, protect_last_n=1, quiet_mode=True,
        config_context_length=window, provider="test",
    )


def _overflow_host(compressor: Any) -> Any:
    """The host surface ``run_preflight_compression`` drives. Its pass commits, aborts (rows unchanged, no
    signal), or no-ops on the signal named in ``host.next_signal``."""

    def compact(messages: Any, _system: Any, **_kw: Any) -> tuple[Any, str]:
        host.passes += 1
        signal = host.next_signal
        if signal == "commit":
            return [messages[-1]], "sys"
        if signal == "lock":
            host._compression_skipped_due_to_lock = "pid=1:tid=1:agent=1:nonce=holder"
        elif signal not in (None, "abort"):
            host._compression_blocked_transient = signal
        return messages, "sys"

    persisted: list[Any] = []
    host = SimpleNamespace(
        context_compressor=compressor, compression_enabled=True, model="m", provider="openrouter",
        base_url="https://openrouter.ai/api/v1", _compression_feasibility_checked=True, max_tokens=None,
        _compression_feasibility_route=None, _last_compression_timed_out=None,
        _emit_status=lambda _m: None, _compress_context=compact, session_id="s1", log_prefix="",
        iteration_budget=SimpleNamespace(refund=lambda: None), _interrupt_requested=False,
        _persist_session=lambda *a, **_k: persisted.append(a), _flush_status_buffer=lambda: None,
        _compression_skipped_due_to_lock=None, _compression_blocked_transient=None, _safe_print=lambda *_a: None,
        _emit_warning=lambda _m: None, _warn_context_overflow_blocked=lambda *_a, **_k: None,
        persisted=persisted, passes=0, next_signal=None,
    )
    return host


def _overflow_turn(host: Any, request_tokens: int, signal: Any = None) -> Any:
    """One provider-proven overflow turn's pre-API gate (fresh per-turn flags, as each turn starts)."""
    from agent.compaction.turn.preflight_flow import PreflightGateVerdict, TurnCompactionGuard, run_preflight_compression

    host.next_signal, host._compression_skipped_due_to_lock, host._compression_blocked_transient = signal, None, None
    host.persisted.clear()
    verdict = PreflightGateVerdict(
        action="fallthrough", pending_moa_prepared_request=None,
        messages=[{"role": "user", "content": "old"}, {"role": "user", "content": "ask"}], active_system_prompt="sys",
        conversation_history=None, api_call_count=1, compression_attempts=0, final_response=None, failed=False,
        _turn_exit_reason=None, _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=True, _last_preflight_pressure=None,
    )
    return run_preflight_compression(
        host, verdict, compressor=host.context_compressor, request_pressure_tokens=request_tokens,
        provider_overflow_preflight=True, defer_preflight=lambda _t: False, moa_prepared_request=None,
        system_message="sys", user_message="ask", max_compression_attempts=3, effective_task_id="t",
        turn_compaction_guard=TurnCompactionGuard(),
    )


@pytest.mark.parametrize("max_attempts", [1, 3], ids=["exhausted", "attempts_left"])
def test_preflight_rechecks_insufficient_progress_after_request_growth(real_agent: Any, max_attempts: int) -> None:
    from agent.compaction.turn.preflight_flow import TurnCompactionGuard, run_preflight_gate
    from agent.conversation_loop import _run_phase

    real_agent.context_compressor = _real_compressor(100_000)
    real_agent._request_pressure_anchored = True
    real_agent._compression_feasibility_checked = True

    def read(call_id: str, chars: int) -> list[dict[str, Any]]:
        call = {"id": call_id, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
        return [{"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call_id, "content": "x" * chars}]

    rows = [{"role": "user", "content": "ask"}, *read("first", 320_000)]
    state = SimpleNamespace(
        _moa_prepared_request=None, pending_moa_prepared_request=None, messages=rows, system_message="sys",
        user_message="ask", active_system_prompt="sys", conversation_history=[], current_turn_user_idx=0,
        api_call_count=1, compression_attempts=0, max_compression_attempts=max_attempts, effective_task_id="t",
        final_response=None, failed=False, _turn_exit_reason=None, _compression_timeout_exhausted=False,
        _preflight_compression_blocked=False, _preflight_blocked_at_tokens=0, _provider_overflow_recovery_pending=False,
        _last_preflight_pressure=None, turn_compaction_guard=TurnCompactionGuard(),
    )

    def gate(tokens: int) -> str:
        return _run_phase(run_preflight_gate, real_agent, state, request_pressure_tokens=tokens).action

    # The only result is unread. A real short-transcript no-op arms structural backoff.
    assert gate(80_000) == "continue" and state.compression_attempts == 1
    assert real_agent.context_compressor._compression_block_reason().startswith("structural_backoff:")
    assert gate(80_000) == "fallthrough" and state._preflight_compression_blocked
    assert gate(84_000) == "fallthrough" and state._preflight_compression_blocked  # exactly 5% growth

    # The next round makes the first result eligible. Admission still owns the attempt budget.
    state.messages.extend(read("second", 48_000))
    action = gate(92_000)
    if max_attempts == 1:
        assert (action, state.compression_attempts) == ("fallthrough", 1)
        assert state.messages[2]["content"] == "x" * 320_000
    else:
        assert (action, state.compression_attempts) == ("continue", 2)
        assert "cache/pruned/" in state.messages[2]["content"]
    assert state.messages[-1]["content"] == "x" * 48_000
    assert not state._preflight_compression_blocked


def _deferred(verdict: Any) -> bool:
    result = verdict.result or {}
    return (verdict.action, result.get("compression_deferred"), result.get("compression_exhausted")) == ("return", True, None)


def _exhausted(verdict: Any) -> bool:
    return verdict.action == "return" and (verdict.result or {}).get("compression_exhausted") is True


@_CONSUMER_SETTINGS
@given(window=st.integers(min_value=64_000, max_value=400_000), share=st.floats(0.5, 0.7))
def test_overflow_that_fits_the_window_is_sent_through_the_summary_cooldown(window: int, share: float) -> None:
    """The provider rejected an earlier send; the rebuilt request is over the threshold but fits the window with
    its output reserve. A summary cooldown must not turn that answerable request into a deferred turn."""
    compressor = _real_compressor(window)
    compressor._record_compression_failure_cooldown(600.0, "summary model unavailable")
    host = _overflow_host(compressor)
    tokens = max(compressor.threshold_tokens, int(compressor.context_length * share))
    verdict = _overflow_turn(host, tokens)
    assert verdict.action == "fallthrough", verdict.result
    assert verdict.result is None and verdict._provider_overflow_recovery_pending is False
    assert host.passes == 0  # no summary bought through the cooldown


@_CONSUMER_SETTINGS
@given(window=st.integers(min_value=32_000, max_value=400_000), over=st.integers(1, 500_000))
def test_overflow_over_the_window_in_cooldown_defers_without_a_summary_call(window: int, over: int) -> None:
    """Negative control: still over the window, the cooldown defers (benign, never exhausted) and buys nothing."""
    compressor = _real_compressor(window)
    compressor._record_compression_failure_cooldown(600.0, "summary model unavailable")
    host = _overflow_host(compressor)
    verdict = _overflow_turn(host, compressor.context_length + over)
    assert _deferred(verdict), verdict.result
    assert host.passes == 0
    assert host.persisted  # the turn's rows survive the deferral


_STEPS = st.sampled_from(["unread_rows", "lock", "cooldown:60", "structural_backoff:30", "abort", "switch"])


@_CONSUMER_SETTINGS
@given(window=st.integers(min_value=32_000, max_value=400_000), steps=st.lists(_STEPS, min_size=1, max_size=10))
@example(window=64_000, steps=["unread_rows", "unread_rows", "abort", "unread_rows"])
@example(window=64_000, steps=["unread_rows", "unread_rows", "switch", "unread_rows", "unread_rows", "unread_rows"])
def test_unread_rows_deferrals_count_one_unbroken_run_in_one_session(window: int, steps: list[str]) -> None:
    """Reference model of the overflow deferral cap on the pre-API overflow gate. Only consecutive
    ``unread_rows`` overflow turns spend it; a lock wait, a self-clearing pause or a session boundary starts a
    new run, and a pass that committed nothing does not. (Committed compactions and answered requests are
    driven through a real agent below.)"""
    compressor = _real_compressor(window)
    host = _overflow_host(compressor)
    tokens = compressor.context_length + 1
    run = 0
    for index, step in enumerate(steps):
        if step == "switch":
            host.session_id = f"s{index + 2}"
            run = 0
            continue
        verdict = _overflow_turn(host, tokens, step)
        if step == "abort":
            assert verdict.action == "continue"  # nothing committed: the run stands
        elif step == "unread_rows":
            run += 1
            if run > OVERFLOW_DEFERRAL_CAP:
                assert _exhausted(verdict), (steps, verdict.result)
                return
            assert _deferred(verdict), (steps, verdict.result)
        else:
            run = 0
            assert _deferred(verdict), (steps, verdict.result)


def _switch_session(agent: Any, session_id: str) -> None:
    """What ``/new``, ``/resume`` and ``/branch`` do: set the id, then reset the session-scoped state."""
    old = agent.session_id
    agent.session_id = session_id
    agent.reset_session_state(old_session_id=old)


def test_a_session_boundary_restarts_the_overflow_deferral_run(real_agent: Any) -> None:
    """Deferrals spent before a session switch never count after it (the gateway resets the session on
    exhaustion), including on returning to the same chat: A → B → A starts A on a fresh run, whether or not
    anything was deferred in B. The cap itself still holds within one stretch."""
    from agent.compaction.turn.preflight_flow import overflow_noop_deferral_reason

    agent = real_agent
    window = agent.context_compressor.context_length
    sessions = iter(range(10**6))

    @_AGENT_SETTINGS
    @given(before=st.integers(1, OVERFLOW_DEFERRAL_CAP), elsewhere=st.integers(0, OVERFLOW_DEFERRAL_CAP),
           round_trip=st.booleans())
    @example(before=OVERFLOW_DEFERRAL_CAP, elsewhere=0, round_trip=True)
    def check(before: int, elsewhere: int, round_trip: bool) -> None:
        first = f"chat-{next(sessions)}"
        _switch_session(agent, first)
        for _ in range(before):
            assert overflow_noop_deferral_reason(agent, window + 1, "unread_rows") == "transient_block"
        _switch_session(agent, f"{first}-other")
        for _ in range(elsewhere):
            assert overflow_noop_deferral_reason(agent, window + 1, "unread_rows") == "transient_block"
        if round_trip:
            _switch_session(agent, first)  # back to the chat that spent ``before`` deferrals
        elif elsewhere:
            _switch_session(agent, f"{first}-third")
        for _ in range(OVERFLOW_DEFERRAL_CAP):
            assert overflow_noop_deferral_reason(agent, window + 1, "unread_rows") == "transient_block"
        assert overflow_noop_deferral_reason(agent, window + 1, "unread_rows") is None  # control: the cap holds

    check()


# -- every committed compaction and every answered request ends the run ----------------------------------


_PROGRESS_STEPS = st.sampled_from(["unread", "commit", "noop", "answer_usage", "answer_bare", "refused_bare"])


def _usage(prompt: int) -> SimpleNamespace:
    """A provider ``usage`` block in the OpenAI chat-completions shape."""
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=8, total_tokens=prompt + 8,
                           prompt_tokens_details=None, completion_tokens_details=None)


def test_every_committed_compaction_and_every_answer_end_the_deferral_run(real_agent: Any) -> None:
    """Reference model on a real agent. The ``unread_rows`` run restarts at every committed compaction (the
    real ``_compress_context`` commit, whichever caller asked) and every accepted reply, with ``usage`` or
    without; a compaction that committed nothing and a refused reply leave it standing."""
    from agent.compaction.turn.preflight_flow import overflow_noop_deferral_reason
    from agent.turn_usage import record_response_usage

    agent = real_agent
    cc = agent.context_compressor
    cc._generate_summary = lambda *_a, **_kw: cc._with_summary_prefix("what happened so far")
    window = cc.context_length
    sessions = iter(range(10**6))

    @_AGENT_SETTINGS
    @given(steps=st.lists(_PROGRESS_STEPS, min_size=1, max_size=10))
    @example(steps=["unread", "unread", "commit", "unread", "unread", "unread"])
    @example(steps=["unread", "unread", "answer_bare", "unread", "unread", "unread"])
    @example(steps=["unread", "unread", "noop", "unread"])
    @example(steps=["unread", "unread", "refused_bare", "unread"])
    def check(steps: list[str]) -> None:
        _switch_session(agent, f"progress-{next(sessions)}")
        cc._session_id = agent.session_id
        run = 0
        for step in steps:
            if step == "unread":
                run += 1
                reason = overflow_noop_deferral_reason(agent, window + 1, "unread_rows")
                if run > OVERFLOW_DEFERRAL_CAP:
                    assert reason is None, steps
                    return
                assert reason == "transient_block", steps
            elif step in ("commit", "noop"):
                rows = _messages(30 if step == "commit" else 1)
                agent._compress_context(rows, "sys", approx_tokens=window, task_id="t", trigger="overflow")
                committed = agent._last_compression_outcome is not None and (
                    agent._last_compression_outcome.status == "committed")
                assert committed is (step == "commit"), (step, agent._last_compression_outcome)
                if committed:
                    run = 0
                cc._structural_no_op_backoff_until = 0.0  # time passes: the no-op's own backoff lapses
            else:
                usage = _usage(1_000) if step == "answer_usage" else None
                record_response_usage(
                    agent, SimpleNamespace(usage=usage, model="test-model"), messages=_messages(2), api_call_count=1,
                    api_duration=0.1, compression_attempts=0, max_compression_attempts=3,
                    accepted=step != "refused_bare",
                )
                if step != "refused_bare":
                    run = 0

    check()


# -- a second rejection after a cooldown resend ----------------------------------------------------------


def _preflight_real(agent: Any, request_tokens: int) -> Any:
    """The pre-API gate of a provider-proven overflow turn, on a real agent."""
    from agent.compaction.turn.preflight_flow import PreflightGateVerdict, TurnCompactionGuard, run_preflight_compression

    rows = _messages(30)
    verdict = PreflightGateVerdict(
        action="fallthrough", pending_moa_prepared_request=None, messages=rows, active_system_prompt="sys",
        conversation_history=list(rows), api_call_count=1, compression_attempts=0, final_response=None,
        failed=False, _turn_exit_reason=None, _compression_timeout_exhausted=False,
        _preflight_compression_blocked=False, _provider_overflow_recovery_pending=True, _last_preflight_pressure=None,
    )
    return run_preflight_compression(
        agent, verdict, compressor=agent.context_compressor, request_pressure_tokens=request_tokens,
        provider_overflow_preflight=True, defer_preflight=lambda _t: False, moa_prepared_request=None,
        system_message="sys", user_message="ask", max_compression_attempts=3, effective_task_id="t",
        turn_compaction_guard=TurnCompactionGuard(),
    )


def _rejected_again(agent: Any, error_text: str, request_tokens: int) -> Any:
    """The provider rejects the resent request: real classification, real context-length recovery."""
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


def test_a_second_rejection_after_a_cooldown_resend_defers_without_buying_summaries(real_agent: Any) -> None:
    """During a summary cooldown, a provider-rejected request that fits by the local estimate is resent. If
    the provider rejects it again without stating a smaller window, the turn defers (benign, never
    exhausted) and buys no summary. Controls that must compress as before: the provider stated a smaller
    window, a request was answered in between, no cooldown was active, or the session changed."""
    agent = real_agent
    # A hosted route: a local single-slot server's unexplained rejection takes its own retryable path.
    agent.base_url = "https://models.example.test/v1"
    cc = agent.context_compressor
    passes: list[str] = []

    def compact(messages: Any, system: Any, **kwargs: Any) -> tuple[Any, Any]:
        passes.append(kwargs.get("trigger", ""))
        return messages, system

    agent._compress_context = compact
    sessions = iter(range(10**6))

    @_AGENT_SETTINGS
    @given(window=st.integers(65_000, 200_000), share=st.floats(0.55, 0.7),
           control=st.sampled_from(["none", "smaller_limit", "answered", "no_cooldown", "switched"]))
    @example(window=65_000, share=0.625, control="none")
    def check(window: int, share: float, control: str) -> None:
        _switch_session(agent, f"resend-{next(sessions)}")
        cc._session_id = agent.session_id
        cc.update_model(agent.model, window, base_url=agent.base_url, provider=agent.provider)
        assert cc.context_length == window
        assert cc.get_active_compression_failure_cooldown() is None
        passes.clear()
        if control != "no_cooldown":
            cc._record_compression_failure_cooldown(600.0, "summary model unavailable")
        tokens = max(cc.threshold_tokens, int(window * share))
        first = _preflight_real(agent, tokens)
        if control == "no_cooldown":
            assert first.action == "continue" and passes  # nothing held the pass back: it ran, nothing resent
            passes.clear()
        else:
            assert first.action == "fallthrough" and first.result is None
            assert passes == []
        if control == "answered":
            from agent.turn_usage import record_response_usage

            record_response_usage(agent, SimpleNamespace(usage=None, model="test-model"), messages=_messages(2),
                                  api_call_count=1, api_duration=0.1, compression_attempts=0,
                                  max_compression_attempts=3)
        if control == "switched":
            _switch_session(agent, f"{agent.session_id}-other")
        error = ("This model's maximum context length is 64000 tokens." if control == "smaller_limit"
                 else "Request rejected: context length exceeded.")
        verdict = _rejected_again(agent, error, tokens)
        result = verdict.result or {}
        if control == "none":
            assert verdict.action == "return" and result.get("compression_deferred") is True, (verdict.action, result)
            assert not result.get("compression_exhausted")
            assert passes == [], "a summary was bought through the cooldown"
        else:
            assert passes, (control, verdict.action, result)
            assert not result.get("compression_deferred"), (control, result)

    check()


# -- a latch that lapses between two reads ---------------------------------------------------------------


class _SteppingClock:
    """``time`` for the compressor module: ``monotonic`` reads ``base`` for its first *lapse_after* calls and then
    jumps far past every latch, so a latch armed at ``base`` lapses between two consecutive reads."""

    def __init__(self, lapse_after: int) -> None:
        self.base = 1_000.0
        self.calls = 0
        self.lapse_after = lapse_after
        self._wall = time.time()

    def monotonic(self) -> float:
        self.calls += 1
        return self.base if self.calls <= self.lapse_after else self.base + 1e9

    def time(self) -> float:
        return self._wall

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


@contextlib.contextmanager
def _clock(lapse_after: int) -> Iterator[_SteppingClock]:
    import agent.compaction.context_compressor as module

    clock, real = _SteppingClock(lapse_after), module.time
    module.time = clock  # type: ignore[assignment]
    try:
        yield clock
    finally:
        module.time = real


def _backed_off_compressor(window: int, lapse_after: int) -> tuple[Any, Any]:
    compressor = _real_compressor(window)
    clock_cm = _clock(lapse_after)
    clock = clock_cm.__enter__()
    clock.lapse_after = 10**9  # arm the latch at ``base``
    compressor._record_structural_no_op("nothing eligible", 2)
    assert compressor._structural_no_op_backoff_until > clock.base
    clock.calls, clock.lapse_after = 0, lapse_after
    return compressor, clock_cm


@_CONSUMER_SETTINGS
@given(window=st.integers(min_value=32_000, max_value=400_000), lapse_after=st.integers(0, 16))
def test_a_latch_lapsing_mid_admission_never_exhausts_an_overflow(window: int, lapse_after: int) -> None:
    """Structural backoff (a latch that lapses on its own clock) expires at an arbitrary read of the overflow
    admission. The turn either defers on the real reason or runs its pass; it never reads the lapse as an
    unrecognised block and exhausts (the gateway resets the session on exhaustion)."""
    compressor, clock_cm = _backed_off_compressor(window, lapse_after)
    try:
        host = _overflow_host(compressor)
        verdict = _overflow_turn(host, compressor.context_length + 1, "commit")
    finally:
        clock_cm.__exit__(None, None, None)
    assert not _exhausted(verdict), (lapse_after, verdict.result)
    assert _deferred(verdict) or (host.passes == 1 and verdict.action == "continue"), (lapse_after, verdict.action)


@_CONSUMER_SETTINGS
@given(window=st.integers(min_value=32_000, max_value=400_000), lapse_after=st.integers(0, 16), bypass=st.booleans())
def test_a_latch_lapsing_mid_gate_is_never_an_unknown_block(window: int, lapse_after: int, bypass: bool) -> None:
    """The pass gate reads the same two facts: it either admits the pass or names the real latch, so a lapse
    never blocks the pass behind an ``unknown`` reason that no consumer can classify as transient."""
    from agent.compaction.conversation_compression import _automatic_compression_gate_blocks

    compressor, clock_cm = _backed_off_compressor(window, lapse_after)
    host = SimpleNamespace(context_compressor=compressor, session_id="s1", _compression_blocked_transient=None)
    try:
        reason = _automatic_compression_gate_blocks(host, bypass)
    finally:
        clock_cm.__exit__(None, None, None)
    assert reason is None or reason.startswith("structural_backoff:"), (lapse_after, reason)
    assert (host._compression_blocked_transient is None) is (reason is None)
