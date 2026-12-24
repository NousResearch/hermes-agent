"""Text-debounce batching for the WhatsApp adapter (issue #35301).

WhatsApp delivers rapid multi-message bursts (forwarded batches, paste-splits)
individually.  Without debounce each fragment triggers a separate agent
invocation, wasting tokens and flooding the user with reply fragments.  This
mirrors the Telegram/WeCom/Feishu pattern.

Batch delays are read from ``config.extra`` (config.yaml), not env vars.
"""

import asyncio
import logging
from unittest.mock import AsyncMock

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
from gateway.session import SessionSource
from tests.waiting import async_wait_until


def _make_adapter(**extra):
    base = {"session_name": "test"}
    base.update(extra)
    return WhatsAppAdapter(PlatformConfig(enabled=True, extra=base))


def _event(text):
    src = SessionSource(
        platform=Platform.WHATSAPP,
        chat_id="chat123",
        chat_type="dm",
        user_id="user1",
        user_name="tester",
    )
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=src)


def test_batch_delays_overridden_via_config_extra():
    adapter = _make_adapter(
        text_batch_delay_seconds="1.5",
        text_batch_split_delay_seconds=3,
    )
    assert adapter._text_batch_delay_seconds == 1.5
    assert adapter._text_batch_split_delay_seconds == 3.0


def test_invalid_config_value_falls_back_to_default():
    adapter = _make_adapter(
        text_batch_delay_seconds="garbage",
        text_batch_split_delay_seconds=-3,
    )
    default = _make_adapter()
    assert adapter._text_batch_delay_seconds == default._text_batch_delay_seconds
    assert adapter._text_batch_split_delay_seconds == default._text_batch_split_delay_seconds


def test_shared_group_senders_get_separate_batches_same_sender_coalesces():
    """With ``group_sessions_per_user: false`` the group is one session, yet each member's text
    stays in its own batch under its own source while one member's burst still coalesces."""
    async def run():
        adapter = _make_adapter(group_sessions_per_user=False, text_batch_delay_seconds=0.05)
        adapter.handle_message = AsyncMock()

        def group_event(text, user_id):
            return MessageEvent(text=text, message_type=MessageType.TEXT, source=SessionSource(
                platform=Platform.WHATSAPP, chat_id="shared@g.us", chat_type="group", user_id=user_id))

        adapter._enqueue_text_event(group_event("from Alice", "15550000001@s.whatsapp.net"))
        adapter._enqueue_text_event(group_event("from Bob", "15550000002@s.whatsapp.net"))
        adapter._enqueue_text_event(group_event("Alice again", "15550000001@s.whatsapp.net"))
        await async_wait_until(lambda: not adapter._pending_text_batches and not adapter._pending_text_batch_tasks,
                               what="text batches flushed")
        return sorted((c.args[0].source.user_id, c.args[0].text) for c in adapter.handle_message.call_args_list)

    assert asyncio.run(run()) == [("15550000001@s.whatsapp.net", "from Alice\nAlice again"),
                                  ("15550000002@s.whatsapp.net", "from Bob")]


def test_poll_votes_dispatch_alone_while_texts_coalesce():
    """A merged event keeps only the first event's metadata, so a vote merged into another vote or
    a text would lose which poll it answers. Votes on one poll can share the bridge's message ID."""
    async def run():
        adapter = _make_adapter(text_batch_delay_seconds=0.05)
        adapter.handle_message = AsyncMock()

        def vote(poll_id, option):
            event = _event(option)
            event.message_id = f"{poll_id}:update:1"
            event.metadata = {"whatsapp_native_type": "pollUpdateMessage",
                              "whatsapp_native": {"pollUpdate": {"pollId": poll_id, "selectedOptions": [option]}}}
            return event

        for event in (_event("part one"), vote("POLL-A", "Yes"), vote("POLL-B", "Yes"),
                      vote("POLL-A", "No"), _event("part two")):
            adapter._enqueue_text_event(event)
        await async_wait_until(lambda: not adapter._pending_text_batches and not adapter._pending_text_batch_tasks,
                               what="text batches flushed")
        events = [c.args[0] for c in adapter.handle_message.call_args_list]
        return sorted((e.text, e.metadata.get("whatsapp_native", {}).get("pollUpdate", {}).get("pollId", ""))
                      for e in events)

    assert asyncio.run(run()) == [("No", "POLL-A"), ("Yes", "POLL-A"), ("Yes", "POLL-B"), ("part one\npart two", "")]


def test_shared_group_flush_info_log_omits_member_phone(caplog):
    """The batch key carries the member's JID in a shared group; INFO lines name it only by digest."""
    async def run():
        adapter = _make_adapter(group_sessions_per_user=False, text_batch_delay_seconds=0.05)
        adapter.handle_message = AsyncMock()
        adapter._enqueue_text_event(MessageEvent(text="hi", message_type=MessageType.TEXT, source=SessionSource(
            platform=Platform.WHATSAPP, chat_id="shared@g.us", chat_type="group", user_id="15550000001@s.whatsapp.net")))
        await async_wait_until(lambda: adapter.handle_message.call_count == 1, what="text batch flushed")

    with caplog.at_level(logging.INFO):
        asyncio.run(run())
    info = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert any("Flushing text batch" in line for line in info)
    assert not [line for line in info if "15550000001" in line]
