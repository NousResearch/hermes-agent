"""Overflow recovery keeps the session unless the session's own history defeated compression.

``compression_exhausted`` makes the gateway move future input off the session, so overflow recovery
may set it only for a context overflow or a 413 whose bytes are mostly prior turns (#167519), and
only after a compaction pass that ran to completion. A Stop during overflow or turn-start
compaction must end the turn ``interrupted``, not with a failure verdict.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_constants import FINISH_REASON_LENGTH, PARTIAL_STREAM_STUB_ID

_HOSTED = "https://openrouter.ai/api/v1"
_OUTPUT_CAP_ERROR = "max_tokens: 65536 > context_window: 200000 - input_tokens: 199000 = available_tokens: 1000"


def _recovery(*, attempts: int, compress=None, messages=None):
    from agent.turn_overflow import _Recovery

    messages = messages or [{"role": "user", "content": "x" * 400}, {"role": "assistant", "content": "y" * 400}]
    agent = SimpleNamespace(
        model="m", provider="openrouter", base_url=_HOSTED, api_key="k", api_mode="chat_completions",
        tools=None, max_tokens=None, session_id="s", log_prefix="", _interrupt_requested=False,
        context_compressor=SimpleNamespace(context_length=200_000, update_model=lambda **kw: None),
        _compress_context=compress or (lambda msgs, system, **kw: (msgs, system)),
        _buffer_vprint=lambda *a, **k: None, _buffer_diagnostic_status=lambda *a, **k: None,
        _flush_status_buffer=lambda: None, _vprint=lambda *a, **k: None, _persist_session=lambda *a: None,
        _try_strip_image_parts_from_tool_messages=lambda *a, **k: False,
    )
    return _Recovery(
        agent=agent, api_messages=messages, system_message="sys", active_system_prompt="sys",
        effective_task_id="t", api_call_count=1, max_compression_attempts=3, messages=messages,
        conversation_history=messages, approx_tokens=150_000, compression_attempts=attempts,
    )


def _payload_too_large(attempts, *, new_turn_dominates=False, pass_outcome=None):
    from agent.turn_overflow import _recover_payload_too_large
    from agent.turn_retry_state import TurnRetryState

    messages = None
    if new_turn_dominates:
        messages = [{"role": "assistant", "content": "y" * 40}, {"role": "user", "content": "z" * 4_000}]
    st = _recovery(attempts=attempts, messages=messages)
    if pass_outcome is not None:
        st.agent._compress_context = _ending_pass(st.agent, pass_outcome)
    return _recover_payload_too_large(st, TurnRetryState()).result


def _ending_pass(agent, outcome):
    """A compaction pass that returns its input unchanged after ``outcome``."""
    from agent.conversation_compression import mark_context_compression_timed_out

    def _pass(msgs, system, **_kw):
        if outcome == "aborted":
            agent.context_compressor._last_compress_aborted = True
        else:
            mark_context_compression_timed_out(agent)
        return msgs, system
    return _pass


def _context_length(attempts, error="prompt is too long: 150000 tokens", *, timed_out=False):
    from agent.conversation_compression import mark_context_compression_timed_out
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    st = _recovery(attempts=attempts)
    if timed_out:
        def _pass(msgs, system, **kw):
            mark_context_compression_timed_out(st.agent)
            return msgs, system
        st.agent._compress_context = _pass
    return _recover_context_length(st, TurnRetryState(), error).result


def _partial_stream_overflow():
    from agent.turn_truncation import recover_from_truncation

    response = SimpleNamespace(
        id=PARTIAL_STREAM_STUB_ID, _overflow_terminal=True, _dropped_tool_names=None,
        choices=[SimpleNamespace(index=0, finish_reason=FINISH_REASON_LENGTH, message=SimpleNamespace(
            role="assistant", content="", tool_calls=None, reasoning_content=None))],
    )
    return recover_from_truncation(
        MagicMock(), response, FINISH_REASON_LENGTH, MagicMock(),
        messages=[{"role": "user", "content": "go"}], conversation_history=None, api_kwargs={},
        api_call_count=0, effective_task_id=None, current_turn_user_idx=None, length_continue_retries=0,
        truncated_response_parts=[], truncated_tool_call_retries=0, retry_count=0, compression_attempts=0,
    ).result


@pytest.mark.parametrize(("producer", "exhausts"), [
    (lambda: _payload_too_large(3), True),
    (lambda: _payload_too_large(0), True),
    (lambda: _payload_too_large(0, pass_outcome="aborted"), False),
    (lambda: _payload_too_large(0, pass_outcome="timed_out"), False),
    (lambda: _payload_too_large(3, new_turn_dominates=True), False),
    (lambda: _payload_too_large(0, new_turn_dominates=True), False),
    (lambda: _context_length(0, timed_out=True), False),
    (lambda: _context_length(3, _OUTPUT_CAP_ERROR), False),
    (lambda: _context_length(0, "max_tokens exceeds the model's output limit"), False),
    (_partial_stream_overflow, False),
    (lambda: _context_length(3), True),
    (lambda: _context_length(0), True),
], ids=[
    "413-history-attempt-cap", "413-history-no-progress", "413-history-summariser-aborted",
    "413-history-summariser-timeout", "413-new-turn-attempt-cap", "413-new-turn-no-progress",
    "summariser-timeout", "output-cap-attempt-cap",
    "output-cap-unparsed", "partial-stream-overflow", "overflow-attempt-cap", "overflow-no-progress",
])
def test_only_a_history_overflow_sets_compression_exhausted(producer, exhausts):
    result = producer()
    assert result["failed"] is True
    assert bool(result.get("compression_exhausted")) is exhausts


def _agent():
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890", base_url=_HOSTED, quiet_mode=True,
            skip_context_files=True, skip_memory=True,
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.save_trajectories = False
    agent.compression_enabled = True
    return agent


def _run(agent, stop_during):
    def _stopped_pass(messages, system, **kwargs):
        stop_during.append(kwargs.get("trigger"))
        agent.hard_interrupt()
        return messages, system  # the Stop aborted the pass before it committed

    history = [{"role": "user", "content": "old request"}, {"role": "assistant", "content": "old answer"}]
    with (
        patch.object(agent, "_compress_context", side_effect=_stopped_pass),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        return agent.run_conversation("continue", conversation_history=history)


def test_stop_during_overflow_compaction_ends_interrupted_and_keeps_session():
    agent = _agent()
    overflow = Exception("prompt is too long: 250000 tokens")  # no limit quoted: compression is the only way out
    overflow.status_code = 400
    agent.client.chat.completions.create.side_effect = [overflow]
    triggers = []

    result = _run(agent, triggers)

    assert "compression_exhausted" not in result
    assert result["interrupted"] is True and not result.get("failed")
    assert triggers == ["overflow"]
    assert agent.client.chat.completions.create.call_count == 1


def test_stop_during_turn_start_preflight_ends_interrupted_and_keeps_session():
    agent = _agent()
    compressor = agent.context_compressor
    compressor.threshold_tokens = 1
    compressor._resolved_context_length = 1  # over the window: a no-progress pass would fail closed
    compressor.should_compress = MagicMock(return_value=True)
    compressor.should_defer_preflight_to_real_usage = MagicMock(return_value=False)
    compressor.get_active_compression_failure_cooldown = MagicMock(return_value=None)
    triggers = []

    result = _run(agent, triggers)

    assert "compression_exhausted" not in result
    assert result["interrupted"] is True and not result.get("failed")
    assert triggers == ["turn_start_threshold"]
    agent.client.chat.completions.create.assert_not_called()


def test_stop_arriving_during_pause_ends_compressed_retry_early():
    """Stop arriving on the first 200ms sleep tick inside interruptible_backoff_sleep exits early
    as interrupted without arming restart_with_compressed_messages."""
    from agent.turn_interrupt_exit import restart_after_compression
    from agent.turn_retry_state import TurnRetryState

    agent = _agent()
    agent._interrupt_requested = False
    retry = TurnRetryState()
    ticks = []

    def stop_on_first_tick(seconds):
        ticks.append(seconds)
        agent._interrupt_requested = True

    with patch.object(agent, "_persist_session"), \
            patch("agent.turn_interrupt_exit.time.sleep", side_effect=stop_on_first_tick):
        result = restart_after_compression(
            agent, retry, messages=[{"role": "user", "content": "q"}], conversation_history=[], api_call_count=1,
        )
    assert len(ticks) == 1
    assert result is not None and result["interrupted"] is True
    assert retry.restart_with_compressed_messages is False


def test_stop_wins_in_restart_after_compression_even_when_pause_is_zero(monkeypatch):
    from agent.turn_interrupt_exit import restart_after_compression
    from agent.turn_retry_state import TurnRetryState

    monkeypatch.setattr("agent.turn_interrupt_exit.COMPRESSION_RETRY_PAUSE_S", 0)
    agent = _agent()
    agent._interrupt_requested = True
    retry = TurnRetryState()
    with patch.object(agent, "_persist_session"), patch("agent.turn_interrupt_exit.time.sleep") as slept:
        result = restart_after_compression(
            agent, retry, messages=[{"role": "user", "content": "q"}], conversation_history=[], api_call_count=1,
        )
    slept.assert_not_called()
    assert result is not None and result["interrupted"] is True
    assert retry.restart_with_compressed_messages is False


def test_stop_during_mid_turn_pre_api_compaction_wins_over_timeout_exhaustion():
    """Stop racing a real mid-turn pre-API compression timeout must end interrupted, never compression_exhausted."""
    from agent.conversation_compression import mark_context_compression_timed_out

    agent = _agent()
    compressor = agent.context_compressor
    compressor.threshold_tokens = 1
    compressor._resolved_context_length = 1
    # Turn-start preflight does not run; mid-turn pre-API compression triggers inside the loop.
    compressor.should_compress = MagicMock(side_effect=[False, True])
    compressor.should_compress_preflight = MagicMock(return_value=False)
    compressor.should_defer_preflight_to_real_usage = MagicMock(return_value=False)
    compressor.get_active_compression_failure_cooldown = MagicMock(return_value=None)
    triggers = []

    def stop_and_timeout(messages, system_message, **kwargs):
        triggers.append(kwargs.get("trigger"))
        agent._interrupt_requested = True
        mark_context_compression_timed_out(agent)
        return messages, system_message

    history = [{"role": "user", "content": "u" * 500}, {"role": "assistant", "content": "a" * 500}]
    with patch.object(agent, "_compress_context", side_effect=stop_and_timeout), \
            patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"), \
            patch.object(agent, "_cleanup_task_resources"):
        result = agent.run_conversation("continue", conversation_history=history)

    assert "compression_exhausted" not in result
    assert result["interrupted"] is True and not result.get("failed")
    assert "pre_api" in triggers
    agent.client.chat.completions.create.assert_not_called()


def test_aborted_summariser_pass_in_overflow_recovery_keeps_session():
    """An aborted summariser pass (auth/quota/network/truncated via _last_compress_aborted=True)
    did not prove the transcript cannot shrink, so overflow recovery keeps the session."""
    from agent.turn_overflow import _recover_context_length
    from agent.turn_retry_state import TurnRetryState

    st = _recovery(attempts=0)
    st.agent.context_compressor._last_compress_aborted = True
    st.agent._compress_context = lambda msgs, system, **kw: (msgs, system)

    verdict = _recover_context_length(st, TurnRetryState(), "prompt is too long: 250000 tokens")
    assert verdict.action == "return" and verdict.result is not None
    assert verdict.result["failed"] is True
    assert "compression_exhausted" not in verdict.result


def test_stop_during_long_context_tier_compaction_ends_interrupted_without_fallthrough():
    """Stop during long_context_tier compaction ends interrupted even when old_ctx <= 200k."""
    from agent.error_classifier import ClassifiedError, FailoverReason
    from agent.turn_recovery import route_classified_error
    from agent.turn_retry_state import TurnRetryState

    agent = _agent()
    agent.context_compressor.context_length = 200_000
    buffered_statuses = []

    def stop_during_compress(messages, system_message, **kwargs):
        agent._interrupt_requested = True
        return messages, system_message

    classified = ClassifiedError(
        reason=FailoverReason.long_context_tier, retryable=True, should_compress=True,
    )
    retry = TurnRetryState()
    msgs = [{"role": "user", "content": "q"}]
    with patch.object(agent, "_compress_context", side_effect=stop_during_compress), \
            patch.object(agent, "_buffer_diagnostic_status", side_effect=buffered_statuses.append), \
            patch.object(agent, "_persist_session"):
        verdict = route_classified_error(
            agent, Exception("extra usage required"), classified, retry,
            error_msg="extra usage required", error_context={}, recovered_with_pool=False,
            base_url=_HOSTED, model="m", messages=msgs, api_messages=msgs, system_message=None,
            active_system_prompt=None, conversation_history=[], retry_count=0, max_retries=3,
            compression_attempts=0, max_compression_attempts=3, api_call_count=1,
            effective_task_id="t",
        )
    assert verdict.action == "return" and verdict.result is not None
    assert verdict.result["interrupted"] is True
    assert "compression_exhausted" not in verdict.result
    assert buffered_statuses == []


def test_stop_during_turn_start_idle_compaction_skips_preflight_and_prune():
    """The real idle pass runs; Stop pressed inside its compaction skips preflight and the prune."""
    import time
    from types import SimpleNamespace

    from agent.turn_context_compaction import run_turn_start_compaction

    agent = _agent()
    agent.compression_idle_compact_after_seconds = 60
    agent._last_activity_ts = time.time() - 3600
    triggers, later = [], []

    def stopped_pass(messages, system, **kwargs):
        triggers.append(kwargs.get("trigger"))
        agent.hard_interrupt()
        return messages, system

    admitted = SimpleNamespace(tokens=50_000, floor_tokens=10_000, last_compaction_tokens=0)
    with patch("agent.turn_context_compaction.idle_compaction_admission", return_value=admitted), \
            patch.object(agent, "_compress_context", side_effect=stopped_pass), \
            patch("agent.turn_context_compaction._preflight_compression", side_effect=lambda *a: later.append("preflight")), \
            patch("agent.turn_proactive_prune.turn_start_cold_prune", side_effect=lambda *a: later.append("prune")):
        run_turn_start_compaction(
            agent, messages=[{"role": "user", "content": "old"}, {"role": "assistant", "content": "a"}],
            system_message=None, active_system_prompt=None, conversation_history=[], current_turn_user_idx=-1,
            user_message="hi", effective_task_id="t",
        )
    assert triggers == ["idle"]
    assert later == []


@pytest.mark.parametrize("retry_path", ["image-shrink", "strip-vision"])
def test_stop_during_a_413_request_shrink_ends_interrupted_without_another_request(retry_path):
    """The 413 shrink paths retry with ``continue``; a Stop that landed meanwhile ends the turn."""
    from agent.turn_overflow import _recover_payload_too_large
    from agent.turn_retry_state import TurnRetryState

    st = _recovery(attempts=0)
    agent = st.agent
    agent.clear_interrupt = lambda preserve_redirect=False: False
    agent._drop_trailing_empty_response_scaffolding = lambda msgs: None

    def shrank_then_stopped(*_a, **_k):
        agent._interrupt_requested = True
        return True

    image_target = 1_000 if retry_path == "image-shrink" else None
    if retry_path == "strip-vision":
        agent._try_strip_image_parts_from_tool_messages = shrank_then_stopped
    with patch("agent.turn_overflow.compute_payload_image_target_bytes", return_value=image_target), \
            patch("agent.turn_overflow.shrink_and_cache_image_parts", side_effect=shrank_then_stopped), \
            patch("agent.interrupt_control.settle_turn_end_steer", return_value=SimpleNamespace(leftover=None)):
        verdict = _recover_payload_too_large(st, TurnRetryState())
    assert verdict.action == "return" and verdict.result is not None
    assert verdict.result["interrupted"] is True
    assert "compression_exhausted" not in verdict.result
