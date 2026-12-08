"""Regression tests for live reasoning streaming on Telegram.

Covers:
- ReasoningStreamer rate-limiting + final frame content (gateway/reasoning_stream.py)
- _hmwa_reasoning_block skips the prepend when reasoning was streamed live
  (reasoning_streamed_live flag), and keeps the block as fallback otherwise.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from gateway.reasoning_stream import ReasoningStreamer
from gateway.platforms.base import utf16_len
from gateway.run_turn_persistence import GatewayTurnPersistenceMixin


class _FakeSendResult:
    success = True
    message_id = "42"


class _FakeAdapter:
    def __init__(self):
        self.calls = []
        self.first_frame = asyncio.Event()

    async def send_or_update_status(self, chat_id, status_key, content, metadata=None):
        self.calls.append(content)
        self.first_frame.set()
        return _FakeSendResult()


@pytest.mark.asyncio
async def test_reasoning_streamer_rate_limits_and_final_frame_complete():
    adapter = _FakeAdapter()
    streamer = ReasoningStreamer(adapter, "123", edit_interval=0.5, status_key="t")
    streamer.start(asyncio.get_running_loop())
    streamer.on_reasoning("chunk-0 ")
    await asyncio.wait_for(adapter.first_frame.wait(), timeout=5)
    for i in range(1, 10):
        streamer.on_reasoning(f"chunk-{i} ")
    streamer.finish()
    assert await streamer.wait(timeout=5)

    assert streamer.streamed_any
    assert len(adapter.calls) == 2
    assert "chunk-9" in adapter.calls[-1]
    assert "💭" in adapter.calls[-1]


def test_reasoning_streamer_render_truncates_tail_under_telegram_cap():
    streamer = ReasoningStreamer(_FakeAdapter(), "1", status_key="t")
    from gateway.reasoning_stream import MAX_REASONING_DISPLAY_CHARS

    rendered = streamer._render("😀" * MAX_REASONING_DISPLAY_CHARS)
    assert utf16_len(rendered) <= 4096
    assert "…" in rendered


def _block(agent_result, show=True):
    fake_self = SimpleNamespace(
        _show_reasoning_for_source=lambda source: show,
        _REASONING_QUOTE_STYLES=GatewayTurnPersistenceMixin._REASONING_QUOTE_STYLES,
    )
    source = SimpleNamespace(platform="telegram")
    return GatewayTurnPersistenceMixin._hmwa_reasoning_block(
        fake_self, agent_result, "the answer", source, False
    )


def test_reasoning_block_skipped_when_streamed_live():
    agent_result = {"last_reasoning": "thinking...", "reasoning_streamed_live": True}
    assert _block(agent_result) == ""


def test_reasoning_block_kept_as_fallback_when_not_streamed():
    agent_result = {"last_reasoning": "thinking..."}
    block = _block(agent_result)
    assert "thinking..." in block
    assert "💭" in block


def test_reasoning_block_empty_when_show_off():
    agent_result = {"last_reasoning": "thinking...", "reasoning_streamed_live": True}
    assert _block(agent_result, show=False) == ""
