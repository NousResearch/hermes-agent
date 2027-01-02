"""Regression tests for long slash-command pastes split by Telegram clients.

Telegram splits messages above 4096 chars into multiple updates.  A long
``/queue <huge prompt>`` paste arrives as a COMMAND chunk near the limit plus
plain TEXT continuation chunk(s).  Before the fix, `_handle_command`
dispatched the command chunk immediately, orphaning the continuation — which
then landed as a separate plain message and interrupted the running agent.

Paste-like command chunks must route through the text-batching pipeline so
continuations merge in before dispatch; short commands stay immediate.
Clients split at paragraph boundaries, so the first chunk can land well
below the near-limit split threshold (regression for #180990).
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig


def _make_adapter():
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = object.__new__(TelegramAdapter)
    adapter.platform = Platform.TELEGRAM
    adapter.config = PlatformConfig(enabled=True, token="fake-token", extra={})
    adapter._bot = SimpleNamespace(id=999, username="test_bot")
    adapter._message_handler = AsyncMock()
    adapter._pending_text_batches = {}
    adapter._pending_text_batch_tasks = {}
    adapter._text_batch_delay_seconds = 0.01
    adapter._text_batch_split_delay_seconds = 0.05
    adapter._mention_patterns = adapter._compile_mention_patterns()
    adapter._forum_lock = asyncio.Lock()
    adapter._forum_command_registered = set()
    adapter._active_sessions = {}
    adapter._pending_messages = {}
    adapter.handle_message = AsyncMock()
    return adapter


def _make_message(text, *, chat_id=12345):
    return SimpleNamespace(
        message_id=42,
        text=text,
        caption=None,
        entities=[],
        caption_entities=[],
        message_thread_id=None,
        is_topic_message=False,
        chat=SimpleNamespace(id=chat_id, type="private", title=None, is_forum=False),
        from_user=SimpleNamespace(id=111, full_name="Test User", first_name="Test"),
        reply_to_message=None,
        date=None,
        location=None,
        photo=None,
        video=None,
        audio=None,
        voice=None,
        document=None,
        sticker=None,
        media_group_id=None,
    )


def _make_update(text):
    return SimpleNamespace(update_id=1, message=_make_message(text), effective_message=None)


@pytest.mark.asyncio
async def test_short_command_dispatched_immediately():
    adapter = _make_adapter()

    await adapter._handle_command(_make_update("/stop"), SimpleNamespace())

    adapter.handle_message.assert_awaited_once()
    assert not adapter._pending_text_batches


@pytest.mark.asyncio
async def test_split_queue_command_merges_with_continuation():
    adapter = _make_adapter()
    first = "/queue " + "x" * 4089  # 4096-char first chunk
    continuation = "y" * 500

    await adapter._handle_command(_make_update(first), SimpleNamespace())
    adapter.handle_message.assert_not_awaited()

    # Continuation arrives as a plain text update moments later.
    await adapter._handle_text_message(_make_update(continuation), SimpleNamespace())

    # Wait past the split-delay flush window.
    await asyncio.sleep(0.3)

    adapter.handle_message.assert_awaited_once()
    dispatched = adapter.handle_message.call_args[0][0]
    assert dispatched.text.startswith("/queue ")
    assert "y" * 500 in dispatched.text
    # One merged event — the continuation never dispatched on its own.
    assert not adapter._pending_text_batches


@pytest.mark.asyncio
async def test_sub_threshold_split_command_merges_with_continuation():
    # First chunk splits at a paragraph boundary below _SPLIT_THRESHOLD
    # (4000) but is still a paste-like command; the continuation must
    # coalesce into the same turn instead of running separately.
    adapter = _make_adapter()
    first = "/skill " + "x" * 2000
    continuation = "y" * 1013

    await adapter._handle_command(_make_update(first), SimpleNamespace())
    adapter.handle_message.assert_not_awaited()

    await adapter._handle_text_message(_make_update(continuation), SimpleNamespace())
    await asyncio.gather(*adapter._pending_text_batch_tasks.values())

    adapter.handle_message.assert_awaited_once()
    dispatched = adapter.handle_message.call_args[0][0]
    assert dispatched.text.startswith("/skill ")
    assert "y" * 1013 in dispatched.text
    assert not adapter._pending_text_batches


QUEUE, SKILL, TAIL = "/queue " + "x" * 1540, "/skill " + "x" * 4089, "y" * 1013


@pytest.mark.asyncio
@pytest.mark.parametrize("sent, runs", [
    # Two commands in a row run as two, in order, and a second piece belongs to the one it follows.
    ([QUEUE, SKILL], [QUEUE, SKILL]),
    ([QUEUE, SKILL[:1650], TAIL], [QUEUE, SKILL[:1650] + "\n" + TAIL]),
    ([QUEUE, "/stop"], [QUEUE, "/stop"]),
    # Behind earlier text a command would lose its leading slash and never run.
    (["z" * 1500, SKILL[:2000]], ["z" * 1500, SKILL[:2000]]),
    (["z" * 1500, SKILL], ["z" * 1500, SKILL]),
    # A second piece that opens with a path is no command (Telegram sends it as text): it stays.
    ([QUEUE, "/home/me/notes.md " + TAIL], [QUEUE + "\n/home/me/notes.md " + TAIL]),
])
async def test_a_new_command_never_joins_what_is_waiting(sent, runs):
    adapter = _make_adapter()
    for text in sent:
        command = text.startswith("/") and not text.startswith("/home/")  # Telegram's own bot_command rule
        handler = adapter._handle_command if command else adapter._handle_text_message
        await handler(_make_update(text), SimpleNamespace())
    await asyncio.gather(*adapter._pending_text_batch_tasks.values())

    assert [call.args[0].text for call in adapter.handle_message.await_args_list] == runs
