"""A Stop that lands during a 413 vision strip ends the turn ``interrupted`` without another request.

The rest of this file's contract (only a history overflow sets ``compression_exhausted``; a Stop during overflow,
turn-start, idle, mid-turn pre-API or long-context-tier compaction, during the compressed-retry pause, or during
a 413 image shrink ends the turn ``interrupted``) is pinned by the zero-mock properties in
``tests/agent/compaction/test_compaction_r2_agent_properties/test_overflow_and_timeout_terminal_properties.py``.
This case stays because the vision strip has no network edge to time a Stop against, and a Stop that is already
pending is taken by the compaction pass that always runs first: removing the interrupt check after the strip in
``agent/turn_overflow.py`` is caught here and by no zero-mock suite.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

_HOSTED = "https://openrouter.ai/api/v1"


def _recovery(*, attempts: int, compress=None, messages=None):
    from agent.turn_overflow import _Recovery

    messages = messages or [{"role": "user", "content": "x" * 400}, {"role": "assistant", "content": "y" * 400}]
    agent = SimpleNamespace(
        model="m", provider="openrouter", base_url=_HOSTED, api_key="k", api_mode="chat_completions",
        tools=None, max_tokens=None, session_id="s", log_prefix="", _interrupt_requested=False,
        _compression_skipped_due_to_lock=None, _compression_blocked_transient=None, _last_compression_timed_out=None,
        context_compressor=SimpleNamespace(context_length=200_000, threshold_tokens=150_000, update_model=lambda **kw: None),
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


@pytest.mark.parametrize("shrank", [True, False], ids=["shrank", "could-not-shrink"])
def test_stop_during_a_413_vision_strip_ends_interrupted_without_another_request(shrank):
    """A Stop that landed during a 413 vision strip ends the turn, whatever the strip did."""
    from agent.turn_overflow import _recover_payload_too_large
    from agent.turn_retry_state import TurnRetryState

    st = _recovery(attempts=0)
    agent = st.agent
    agent.clear_interrupt = lambda preserve_redirect=False: False
    agent._drop_trailing_empty_response_scaffolding = lambda msgs: None

    def shrank_then_stopped(*_a, **_k):
        agent._interrupt_requested = True
        return shrank

    agent._try_strip_image_parts_from_tool_messages = shrank_then_stopped
    with patch("agent.turn_overflow.compute_payload_image_target_bytes", return_value=None), \
            patch("agent.interrupt_control.settle_turn_end_steer", return_value=SimpleNamespace(leftover=None, user_stop=False)):
        verdict = _recover_payload_too_large(st, TurnRetryState())
    assert verdict.action == "return" and verdict.result is not None
    assert verdict.result["interrupted"] is True
    assert "compression_exhausted" not in verdict.result
