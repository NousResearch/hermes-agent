"""An abandoned Google Chat turn (its coroutine closed by GC, on any thread) retires its own
"thinking" card: the next reply must not patch into it, and a newer turn's card is left alone."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.i18n import t
from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key
from tests.gateway.test_google_chat import _base_config
from plugins.platforms.google_chat.adapter import GoogleChatAdapter

CHAT = "spaces/S"


def _adapter(tmp_path):
    from plugins.platforms.google_chat.adapter import _ThreadCountStore
    adapter = GoogleChatAdapter(_base_config())
    adapter._loop = asyncio.get_running_loop()
    adapter._chat_api = MagicMock()
    adapter._thread_count_store = _ThreadCountStore(tmp_path / "counts.json")
    adapter.config.typing_indicator = False  # the card is placed by hand below
    return adapter


def _event(message_id):
    source = SessionSource(platform=Platform("google_chat"), chat_id=CHAT, chat_type="dm")
    return MessageEvent(text="hi", message_type=MessageType.TEXT, source=source, message_id=message_id)


@pytest.mark.asyncio
async def test_abandoned_turn_retires_its_card_on_owner_loop(tmp_path):
    adapter = _adapter(tmp_path)
    owner = asyncio.get_running_loop()
    patched = asyncio.Event()
    labels = []

    async def patch(name, body):
        assert asyncio.get_running_loop() is owner
        labels.append((name, body["text"]))
        patched.set()

    adapter._patch_message = AsyncMock(side_effect=patch)
    gate = asyncio.Event()

    async def suspend(event):
        adapter._typing_messages[CHAT] = "spaces/S/messages/THINK"
        await gate.wait()

    adapter._message_handler = suspend
    event = _event("spaces/S/messages/IN1")
    turn = adapter._process_message_in_task(event, build_session_key(event.source))
    turn.send(None)
    await asyncio.to_thread(turn.close)
    # Untracked at once: a reply sent before the owner loop runs creates its own message.
    assert CHAT not in adapter._typing_messages
    await asyncio.wait_for(patched.wait(), timeout=5)
    assert labels == [("spaces/S/messages/THINK", t("platform.google_chat.typing.no_reply"))]


@pytest.mark.asyncio
async def test_abandoning_an_older_turn_leaves_the_newer_turns_card(tmp_path):
    adapter = _adapter(tmp_path)
    adapter._patch_message = AsyncMock()
    older, newer = _event("spaces/S/messages/IN1"), _event("spaces/S/messages/IN2")
    from gateway.run_turn_followup_ack import _followup_processing_hooks_apply
    assert not _followup_processing_hooks_apply(adapter, newer)  # only finish after the outer send
    adapter._start_typing_refresh(older, asyncio.Event(), None)
    adapter._start_typing_refresh(newer, asyncio.Event(), None)
    adapter._typing_messages[CHAT] = "spaces/S/messages/NEWER_THINK"
    await asyncio.to_thread(adapter.on_processing_abandoned, older)
    for _ in range(3):  # let any scheduled callback and its task run
        await asyncio.sleep(0)
    assert adapter._typing_messages[CHAT] == "spaces/S/messages/NEWER_THINK"
    adapter._patch_message.assert_not_awaited()
