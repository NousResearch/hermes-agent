"""A slash command arriving inside a gateway text-batch window must keep its own turn.

Merging it into the pending text batch hides the leading slash, so get_command()
returns None downstream and the command is silently discarded instead of taking
the active-session bypass (issue #162716).
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SessionSource
from gateway.platforms.event import MessageEvent, MessageType
from tests.waiting import async_wait_until


def _event(text: str) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.DISCORD, chat_id="12345", chat_type="dm"),
    )


def _make_adapter():
    from plugins.platforms.discord.adapter import DiscordAdapter

    adapter = object.__new__(DiscordAdapter)
    adapter._platform = adapter.platform = Platform.DISCORD
    adapter.config = PlatformConfig(enabled=True, token="test-token")
    adapter._pending_text_batches = {}
    adapter._pending_text_batch_tasks = {}
    adapter._text_batch_delay_seconds = 0.1
    adapter._text_batch_split_delay_seconds = 0.3
    adapter._active_sessions = {}
    adapter._pending_messages = {}
    adapter._message_handler = AsyncMock()
    adapter.handle_message = AsyncMock()
    return adapter


@pytest.mark.asyncio
async def test_command_is_not_merged_into_pending_text_batch():
    adapter = _make_adapter()

    adapter._enqueue_text_event(_event("please summarize the report"))
    adapter._enqueue_text_event(_event("/approve"))

    await async_wait_until(
        lambda: len(adapter.handle_message.await_args_list) == 2,
        what="both the text batch and the command to be dispatched")

    dispatched = [call.args[0].text for call in adapter.handle_message.await_args_list]
    assert dispatched == ["please summarize the report", "/approve"]
    assert adapter.handle_message.await_args_list[1].args[0].get_command() == "approve"


@pytest.mark.asyncio
async def test_command_without_pending_batch_dispatches_immediately():
    adapter = _make_adapter()

    adapter._enqueue_text_event(_event("/deny"))
    for _ in range(5):  # yield only; no wall-clock delay (the 0.1s batch timer must not run)
        await asyncio.sleep(0)

    assert adapter.handle_message.await_count == 1
    assert adapter.handle_message.await_args_list[0].args[0].get_command() == "deny"


@pytest.mark.asyncio
async def test_text_chunk_after_command_cannot_cancel_it():
    adapter = _make_adapter()

    adapter._enqueue_text_event(_event("/approve"))
    adapter._enqueue_text_event(_event("a follow-up question"))
    await async_wait_until(
        lambda: len(adapter.handle_message.await_args_list) == 2,
        what="both the command and the follow-up text to be dispatched")

    dispatched = [call.args[0].text for call in adapter.handle_message.await_args_list]
    assert dispatched == ["/approve", "a follow-up question"]
