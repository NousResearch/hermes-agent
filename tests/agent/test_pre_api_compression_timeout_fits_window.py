"""A timed-out mid-turn pre-API compression sends a request that still fits the model window.

Regression for a slow local summariser: ~270K tokens on a 360K window hit the 600s total
ceiling, the pre-API gate ended the turn as ``compression_exhausted`` with zero provider calls,
and the messaging gateway auto-reset a session that still fit. The turn-start preflight already
sends a fitting request after a timeout (#113646, #114594); the pre-API gate must agree.

The fall-through itself and the provider-proven overflow that still fails closed are zero-mock properties in
``tests/agent/compaction/test_overflow_413_feasibility_timeout_properties.py`` and
``tests/agent/compaction/test_compaction_r2_agent_properties/test_overflow_and_timeout_terminal_properties.py``.
This case stays for the bookkeeping the timed-out pass gives back (attempt, pressure baseline, prepared MoA
request): in a real turn the timeout arms the summary cooldown, so no second pass in the same turn can observe
the refunded attempt; deleting the refund in ``preflight_flow.py`` is caught here and by no zero-mock suite.
"""

from __future__ import annotations

from agent.compaction.turn.preflight_flow import TurnCompactionGuard
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _no_compression_sleep(monkeypatch):
    import time as _time

    monkeypatch.setattr(_time, "sleep", lambda *_a, **_k: None)
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **k: 0.0)


def test_timed_out_proactive_pre_api_pass_gives_back_its_bookkeeping():
    """A proactive pass falls through to the API call and undoes the pass's bookkeeping
    (attempt, progress baseline, prepared MoA request)."""
    provider_overflow_preflight = False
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

    assert v.action == "fallthrough"
    assert (v.compression_attempts, v._last_preflight_pressure) == (0, None)
    assert v.pending_moa_prepared_request is None
