"""Regression tests for treating compression pool saturation as a transient defer.

When all 4 workers in the shared compression executor are busy with sibling
sessions/subagents, ``_try_admit_compression_job()`` refuses admission fast with
``failure_class='pool_saturated'``. That refusal is transient contention, not
evidence that the session is incompressible:

1. ``run_compress_context_with_progress_timeout`` sets
   ``_compression_blocked_transient = 'pool_saturated'`` on refusal and clears a
   stale ``'pool_saturated'`` signal on the next entry.
2. ``compress_after_tool_results`` refunds ``compression_attempts`` on transient
   blocks (matching ``run_preflight_compression`` and its own docstring).
3. ``run_preflight_compression`` refunds ``compression_attempts`` on ordinary
   preflight and returns soft ``compression_deferred`` (not
   ``compression_exhausted``) on a forced ``provider_overflow_preflight``.
4. Turn-start ``_run_preflight_passes`` defers without arming ``out.blocked`` or
   failing closed on ``pool_saturated``.
5. ``OverflowRecovery.compress`` returns soft ``compression_deferred`` with a
   busy-pool message instead of counting toward exhaustion.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.conversation_compression import (
    CompressionCommitFence,
    compression_blocked_transiently,
    run_compress_context_with_progress_timeout,
)
from agent.turn_context_compaction import CompactionOutcome, _run_preflight_passes
from agent.turn_overflow import _Recovery
from agent.turn_preflight import (
    PreflightGateVerdict,
    compress_after_tool_results,
    run_preflight_compression,
)
from agent.turn_retry_state import TurnRetryState


def _make_compressor(*, threshold_tokens: int = 345_000, context_length: int = 460_000):
    return SimpleNamespace(
        threshold_tokens=threshold_tokens,
        context_length=context_length,
        last_prompt_tokens=threshold_tokens + 10_000,
        awaiting_real_usage_after_compression=False,
        should_compress=lambda tokens: tokens >= threshold_tokens,
        get_active_compression_failure_cooldown=lambda: None,
    )


def test_pool_saturated_sets_and_clears_transient_signal():
    agent = SimpleNamespace(
        session_id="sess-pool-sat",
        _compression_attempt_id="att-1",
        _compression_blocked_transient=None,
        context_compressor=SimpleNamespace(
            _last_compression_telemetry=None,
            _last_summary_fallback_used=False,
            _last_aux_model_failure_model=None,
        ),
    )
    msgs = [{"role": "user", "content": "hello"}]

    with patch("agent.conversation_compression._try_admit_compression_job", return_value=False):
        out_msgs, out_prompt = run_compress_context_with_progress_timeout(
            worker=lambda _fence: ([], "should-not-run"),
            messages=msgs,
            system_prompt_fallback="fallback",
            idle_timeout_seconds=1.0,
            total_ceiling_seconds=2.0,
            fence=CompressionCommitFence(),
            telemetry_agent=agent,
            stall_fallback=False,
        )

    assert out_msgs is msgs
    assert out_prompt == "fallback"
    assert agent._compression_blocked_transient == "pool_saturated"
    assert compression_blocked_transiently(agent) is True

    # A subsequent admitted run clears the stale pool_saturated signal even with a stub worker.
    out_msgs2, out_prompt2 = run_compress_context_with_progress_timeout(
        worker=lambda _fence: ([{"role": "user", "content": "compacted"}], "ok"),
        messages=msgs,
        system_prompt_fallback="fallback",
        idle_timeout_seconds=1.0,
        total_ceiling_seconds=2.0,
        fence=CompressionCommitFence(),
        telemetry_agent=agent,
        stall_fallback=False,
    )
    assert out_prompt2 == "ok"
    assert out_msgs2 != msgs
    assert agent._compression_blocked_transient is None
    assert compression_blocked_transiently(agent) is False


def test_compress_after_tool_results_refunds_transient_block_but_not_permanent_noop():
    msgs = [
        {"role": "user", "content": "work"},
        {"role": "assistant", "content": "ok"},
        {"role": "tool", "content": "result"},
    ]

    def _run_post_tool(transient_signal):
        comp = _make_compressor()
        agent = SimpleNamespace(
            compression_enabled=True,
            context_compressor=comp,
            tools=None,
            _usage_anchor=None,
            _current_turn_message_uid=None,
            _compression_skipped_due_to_lock=None,
            _compression_blocked_transient=None,
            _safe_print=lambda *_a, **_k: None,
            _warn_context_overflow_blocked=MagicMock(),
        )

        def _fake_compress(m, s, **_kw):
            agent._compression_blocked_transient = transient_signal
            return m, s

        agent._compress_context = _fake_compress
        with patch("agent.turn_preflight.ensure_compression_feasibility_checked"), patch(
            "agent.turn_preflight.conversation_history_after_compression",
            side_effect=lambda _a, _m, h: h,
        ):
            return compress_after_tool_results(
                agent,
                messages=msgs,
                system_message="sys",
                user_message="work",
                active_system_prompt="sys",
                conversation_history=None,
                compression_attempts=0,
                max_compression_attempts=3,
                effective_task_id="t1",
                final_response=None,
                turn_exit_reason=None,
                current_turn_user_idx=0,
            )

    deferred = _run_post_tool("pool_saturated")
    assert deferred.compression_attempts == 0
    assert deferred.messages is msgs

    permanent_noop = _run_post_tool(None)
    assert permanent_noop.compression_attempts == 1


def test_run_preflight_compression_defers_on_pool_saturated_ordinary_and_overflow():
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]

    def _run_preflight(*, provider_overflow_preflight: bool):
        comp = _make_compressor()
        agent = SimpleNamespace(
            compression_enabled=True,
            context_compressor=comp,
            model="test-model",
            session_id="sess-pre",
            _interrupt_requested=False,
            _compression_skipped_due_to_lock=None,
            _compression_blocked_transient=None,
            _emit_status=MagicMock(),
            _flush_status_buffer=MagicMock(),
            _persist_session=MagicMock(),
        )

        def _fake_compress(m, s, **_kw):
            agent._compression_blocked_transient = "pool_saturated"
            return m, s

        agent._compress_context = _fake_compress
        verdict = PreflightGateVerdict(
            action="",
            pending_moa_prepared_request=None,
            messages=msgs,
            active_system_prompt="sys",
            conversation_history=None,
            api_call_count=2,
            compression_attempts=0,
            final_response=None,
            failed=False,
            _turn_exit_reason=None,
            _compression_timeout_exhausted=False,
            _preflight_compression_blocked=False,
            _provider_overflow_recovery_pending=provider_overflow_preflight,
            _last_preflight_pressure=None,
        )
        with patch("agent.turn_preflight.ensure_compression_feasibility_checked"), patch(
            "agent.turn_preflight._maybe_grow_local_window", create=True, return_value=None
        ), patch(
            "agent.conversation_loop._maybe_grow_local_window", return_value=None
        ):
            out = run_preflight_compression(
                agent,
                verdict,
                compressor=comp,
                request_pressure_tokens=400_000,
                provider_overflow_preflight=provider_overflow_preflight,
                defer_preflight=lambda _t: False,
                moa_prepared_request=None,
                system_message="sys",
                user_message="hi",
                max_compression_attempts=3,
                effective_task_id="t1",
            )
        return agent, out

    _, ordinary = _run_preflight(provider_overflow_preflight=False)
    assert ordinary.action == "fallthrough"
    assert ordinary.compression_attempts == 0
    assert ordinary._last_preflight_pressure is None

    agent_ovf, overflow = _run_preflight(provider_overflow_preflight=True)
    assert overflow.action == "return"
    assert overflow.compression_attempts == 0
    assert overflow.result is not None
    assert overflow.result.get("compression_deferred") is True
    assert overflow.result.get("failed") is False
    assert overflow.result.get("compression_exhausted") is None
    assert "busy across other active sessions" in overflow.result.get("final_response", "")
    agent_ovf._persist_session.assert_called_once()


def test_turn_start_preflight_defers_without_blocking_on_pool_saturated():
    comp = _make_compressor(threshold_tokens=65_536, context_length=131_072)
    agent = SimpleNamespace(
        context_compressor=comp,
        session_id="sess-turn-start",
        model="m",
        max_compression_attempts=3,
        _interrupt_requested=False,
        _emit_status=MagicMock(),
        _compression_skipped_due_to_lock=None,
        _compression_blocked_transient=None,
    )

    def _fake_compress(m, s, **_kw):
        agent._compression_blocked_transient = "pool_saturated"
        return m, s

    agent._compress_context = _fake_compress
    out = CompactionOutcome(
        messages=[{"role": "user", "content": "hi"}],
        active_system_prompt="sys",
        conversation_history=None,
        current_turn_user_idx=0,
    )
    with patch("agent.turn_context._preflight_request_tokens", return_value=356_113), patch(
        "agent.turn_context_compaction.automatic_compaction_status_message", return_value=""
    ):
        _run_preflight_passes(agent, out, comp, 356_113, "sys", "t1")

    assert out.blocked is False


def test_overflow_recovery_returns_soft_defer_on_pool_saturated():
    msgs = [{"role": "user", "content": "big"}, {"role": "assistant", "content": "ok"}]
    agent = SimpleNamespace(
        session_id="sess-ovf",
        _interrupt_requested=False,
        _compression_skipped_due_to_lock=None,
        _compression_blocked_transient=None,
        _flush_status_buffer=MagicMock(),
        _persist_session=MagicMock(),
    )

    def _fake_compress(m, s, **_kw):
        agent._compression_blocked_transient = "pool_saturated"
        return m, s

    agent._compress_context = _fake_compress
    rec = _Recovery(
        agent=agent,
        messages=msgs,
        api_messages=list(msgs),
        active_system_prompt="sys",
        system_message="sys",
        conversation_history=None,
        approx_tokens=450_000,
        effective_task_id="t1",
        api_call_count=3,
        compression_attempts=1,
        max_compression_attempts=3,
        overflow_reason="context_length",
    )
    verdict = rec.compress(450_000, TurnRetryState())
    assert verdict is not None
    assert verdict.action == "return"
    assert rec.compression_attempts == 0
    assert verdict.result is not None
    assert verdict.result.get("compression_deferred") is True
    assert verdict.result.get("failed") is False
    assert "busy across other active sessions" in verdict.result.get("final_response", "")
