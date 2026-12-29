"""A timed-out mid-turn pre-API compression sends a request that still fits the model window.

Regression for a slow local summariser: ~270K tokens on a 360K window hit the 600s total
ceiling, the pre-API gate ended the turn as ``compression_exhausted`` with zero provider calls,
and the messaging gateway auto-reset a session that still fit. The turn-start preflight already
sends a fitting request after a timeout (#113646, #114594); the pre-API gate must agree.
"""

from __future__ import annotations

from agent.compaction.turn.preflight_flow import TurnCompactionGuard
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent


@pytest.fixture(autouse=True)
def _no_compression_sleep(monkeypatch):
    import time as _time

    monkeypatch.setattr(_time, "sleep", lambda *_a, **_k: None)
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **k: 0.0)


def _make_agent(*, context_length: int):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.save_trajectories = False
    agent.compression_enabled = True
    compressor = agent.context_compressor
    compressor.protect_first_n = 0
    compressor.protect_last_n = 0
    compressor._threshold_tokens = 1
    compressor._resolved_context_length = context_length
    compressor.should_compress = MagicMock(return_value=True)
    compressor.should_compress_info = MagicMock(return_value=(True, None))
    # Turn-start preflight defers a rough estimate not yet anchored on real usage, so the
    # mid-turn pre-API gate is the pass that compresses (as in the reported session).
    deferrals = iter([True])
    compressor.should_defer_preflight_to_real_usage = MagicMock(
        side_effect=lambda _tokens: next(deferrals, False)
    )
    compressor.get_active_compression_failure_cooldown = MagicMock(return_value=None)
    return agent


def _mock_response(content="done"):
    msg = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None, reasoning=None)
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    resp = SimpleNamespace(choices=[choice], model="test/model")
    resp.usage = None
    return resp


def _run_with_timed_out_compression(agent):
    compression_calls = []

    def _timed_out(messages, _system_message, **_kwargs):
        compression_calls.append(1)
        from agent.compaction.conversation_compression import (
            mark_context_compression_timed_out,
            reset_context_compression_timeout_outcome,
        )

        reset_context_compression_timeout_outcome(agent)
        mark_context_compression_timed_out(agent)
        return messages, agent._cached_system_prompt

    agent._compress_context = _timed_out
    history = [
        {"role": "user", "content": "old request"},
        {"role": "assistant", "content": "old response"},
    ]
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("continue", conversation_history=history)
    return result, compression_calls


def test_timed_out_pre_api_compression_sends_a_request_that_fits_the_window():
    agent = _make_agent(context_length=1_000_000)
    agent.client.chat.completions.create.return_value = _mock_response()

    result, compression_calls = _run_with_timed_out_compression(agent)

    assert compression_calls
    assert agent.client.chat.completions.create.call_count == 1
    assert result.get("compression_exhausted") is not True
    assert result["completed"] is True
    assert result["final_response"] == "done"


@pytest.mark.parametrize("provider_overflow_preflight", [False, True], ids=["proactive", "provider_overflow"])
def test_timed_out_pre_api_pass_on_a_fitting_request(provider_overflow_preflight):
    """A proactive pass falls through to the API call and undoes the pass's bookkeeping
    (attempt, progress baseline, prepared MoA request); a provider-proven overflow still
    fails closed."""
    from agent.compaction.conversation_compression import (
        mark_context_compression_timed_out, reset_context_compression_timeout_outcome,
    )
    from agent.compaction.turn.preflight_flow import PreflightGateVerdict, run_preflight_compression

    def _timed_out(messages, _system, **_kwargs):
        reset_context_compression_timeout_outcome(agent)
        mark_context_compression_timed_out(agent)
        return messages, "sys"

    compressor = SimpleNamespace(
        threshold_tokens=1_000, context_length=200_000, should_compress=lambda _tokens: True,
    )
    agent = SimpleNamespace(
        context_compressor=compressor, compression_enabled=True, model="m", provider="openrouter",
        base_url="https://openrouter.ai/api/v1", _compression_feasibility_checked=True,
        _compression_feasibility_route=None, _last_compression_timed_out=None,
        _emit_status=lambda _msg: None, _compress_context=_timed_out,
        iteration_budget=SimpleNamespace(refund=lambda: None), _interrupt_requested=False,
        _compression_skipped_due_to_lock=None, _compression_blocked_transient=None,
    )
    messages = [{"role": "user", "content": "old"}, {"role": "user", "content": "ask"}]
    prepared_moa = {"messages": messages, "guidance": "for this request only"}
    v = PreflightGateVerdict(
        action="fallthrough", pending_moa_prepared_request=None, messages=messages,
        active_system_prompt="sys", conversation_history=None, api_call_count=1,
        compression_attempts=0, final_response=None, failed=False, _turn_exit_reason=None,
        _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=provider_overflow_preflight, _last_preflight_pressure=None,
    )

    v = run_preflight_compression(
        agent, v, compressor=compressor, request_pressure_tokens=5_000,
        provider_overflow_preflight=provider_overflow_preflight, defer_preflight=lambda _tokens: False,
        moa_prepared_request=prepared_moa, system_message="sys", user_message="ask",
        max_compression_attempts=3, effective_task_id="task",
        turn_compaction_guard=TurnCompactionGuard(),
    )

    if provider_overflow_preflight:
        assert v.action == "break"
        assert v._turn_exit_reason == "context_compression_timeout"
        assert v._compression_timeout_exhausted is True
    else:
        assert v.action == "fallthrough"
        assert (v.compression_attempts, v._last_preflight_pressure) == (0, None)
        assert v.pending_moa_prepared_request is None
