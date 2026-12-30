"""Uncompressed context overflow guardrail (#89297).

When compression is explicitly disabled (``compression.enabled: false``),
sessions can grow past the model context window with nothing to shrink them.
The conversation loop's pre-API site warns (deduped, actionable); the
turn-context preflight re-arms the dedup once the session is back under the
window so a later re-overflow warns again.

The fake binds the PRODUCTION ``_warn_uncompressed_context_overflow`` /
``_clear_context_overflow_warn`` methods so their dedup logic is actually
under test (not a reimplementation).
"""

from __future__ import annotations

import types
from unittest.mock import MagicMock

from agent.compaction.turn.preflight_flow import run_turn_start_compaction
from agent.turn_context import TurnContext
from run_agent import AIAgent
from tests.agent.test_turn_context import _FakeAgent, _build

class _FakeUncompressedAgent(_FakeAgent):
    """Agent stub with compression disabled, bound to the REAL warn methods."""

    # Production methods under test — bound from AIAgent so the dedup key
    # handling and message text cannot silently drift from what ships.
    _warn_uncompressed_context_overflow = (
        AIAgent._warn_uncompressed_context_overflow
    )
    _clear_context_overflow_warn = AIAgent._clear_context_overflow_warn

    def __init__(self, model="deepseek-v4-flash", context_length=10_000):
        super().__init__()
        self.model = model
        self.provider = "deepseek"
        self.compression_enabled = False
        self.context_compressor = types.SimpleNamespace(
            protect_first_n=2,
            protect_last_n=2,
            context_length=context_length,
            threshold_tokens=int(context_length * 0.75),
            last_prompt_tokens=-1,
        )

def _oversized_history(n_turns: int = 10) -> list:
    large_turn = "Large context content " * 500  # ~2,500 tokens each
    history = []
    for i in range(n_turns):
        history.append({"role": "user", "content": f"Turn {i}: {large_turn}"})
        history.append({"role": "assistant", "content": f"Reply {i}: {large_turn}"})
    return history

def test_production_warn_emits_once_and_dedups():
    """The real method warns once, then dedups identical overflows."""
    agent = _FakeUncompressedAgent(context_length=10_000)
    agent._emit_warning = MagicMock()

    agent._warn_uncompressed_context_overflow(15_000, 10_000)
    agent._warn_uncompressed_context_overflow(16_000, 10_000)

    agent._emit_warning.assert_called_once()
    msg = agent._emit_warning.call_args[0][0]
    assert "compression.enabled: false" in msg
    assert "10,000 tokens" in msg


def test_preflight_rearm_clears_dedup_when_back_under_window():
    """The turn-context preflight re-arms the dedup once the session fits
    again (e.g. after a manual /compress), so growth past the window later
    warns a second time."""
    agent = _FakeUncompressedAgent(context_length=128_000)
    agent._emit_warning = MagicMock()
    # Simulate a previously fired warning.
    agent._last_ctx_overflow_warn = ("uncompressed_ctx_overflow", 128_000)

    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]
    tctx = _build(agent, conversation_history=history)
    assert isinstance(tctx, TurnContext)

    # Preflight cleared the dedup — the next overflow warns again.
    assert agent._last_ctx_overflow_warn is None
    agent._warn_uncompressed_context_overflow(200_000, 128_000)
    agent._emit_warning.assert_called_once()

def test_preflight_does_not_rearm_while_still_over_window():
    """While the session is still over the window, the dedup must survive
    the preflight (no per-turn warn spam)."""
    agent = _FakeUncompressedAgent(context_length=10_000)
    agent._emit_warning = MagicMock()
    agent._last_ctx_overflow_warn = ("uncompressed_ctx_overflow", 10_000)

    tctx = _build(agent, conversation_history=_oversized_history())
    assert isinstance(tctx, TurnContext)

    assert agent._last_ctx_overflow_warn == ("uncompressed_ctx_overflow", 10_000)
    agent._emit_warning.assert_not_called()

def test_multimodal_content_forces_real_estimate_in_rearm_gate():
    """List (multimodal) content defeats a char count, so the cheap pre-check must hand it to the
    real estimator. Real ``AIAgent`` with compression off, driven through turn-start compaction:
    a small multimodal session is under the window (dedup re-armed); one whose text part alone
    exceeds the window stays deduped, which a char count that skips list content would clear."""
    agent = AIAgent(
        api_key="test-key-1234567890", base_url="http://127.0.0.1:9/v1", model="test/model",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
    )
    agent.compression_enabled = False
    window = agent.context_compressor.context_length
    deduped = ("uncompressed_ctx_overflow", window)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}

    def dedup_after_turn_start(text: str):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": text}, image]},
            {"role": "assistant", "content": "looking"},
            {"role": "user", "content": "and now?"},
        ]
        agent._last_ctx_overflow_warn = deduped
        run_turn_start_compaction(
            agent, messages=messages, system_message="sys", active_system_prompt="sys",
            conversation_history=None, current_turn_user_idx=2, user_message="and now?",
            effective_task_id="t",
        )
        return agent._last_ctx_overflow_warn

    assert dedup_after_turn_start("look at this") is None
    assert dedup_after_turn_start("x" * (window * 5)) == deduped
