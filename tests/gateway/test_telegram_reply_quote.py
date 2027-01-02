"""Tests for Telegram native partial-quote handling in _build_message_event.

When a Telegram user replies using Telegram's native quote feature to
select only part of a prior message, the adapter must use ``message.quote.text``
(the user-selected substring) rather than ``message.reply_to_message.text``
(the entire replied-to message). Otherwise the agent receives the full prior
message as ``reply_to_text``, which can cause it to act on unrelated
actionable-looking text the user did not quote (#22619).
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter


def _make_adapter():
    return TelegramAdapter(PlatformConfig(enabled=True, token="***", extra={}))


def _make_message(
    text="follow-up",
    reply_to_text=None,
    reply_to_caption=None,
    reply_to_id=42,
    quote_text=None,
    reply_to_entities=None,
    reply_to_caption_entities=None,
    quote_position=None,
):
    chat = SimpleNamespace(id=111, type="private", title=None, full_name="Alice")
    user = SimpleNamespace(id=42, full_name="Alice")

    reply_to_message = None
    if reply_to_text is not None or reply_to_caption is not None:
        reply_to_message = SimpleNamespace(
            message_id=reply_to_id,
            text=reply_to_text,
            caption=reply_to_caption,
            entities=reply_to_entities,
            caption_entities=reply_to_caption_entities,
        )

    quote = None
    if quote_text is not None:
        quote = SimpleNamespace(text=quote_text, position=quote_position)

    return SimpleNamespace(
        chat=chat,
        from_user=user,
        text=text,
        message_thread_id=None,
        message_id=1001,
        reply_to_message=reply_to_message,
        quote=quote,
        date=None,
        forum_topic_created=None,
    )


def test_native_partial_quote_used_as_reply_to_text():
    """When ``message.quote`` is present, prefer the selected substring."""
    from gateway.platforms.event import MessageType

    adapter = _make_adapter()
    msg = _make_message(
        text="mark this one as done",
        reply_to_text=(
            "Briefing:\n- Item A: deploy fix\n- Item B: rotate keys\n- Item C: update docs"
        ),
        quote_text="Item B: rotate keys",
    )

    event = adapter._build_message_event(msg, MessageType.TEXT)

    assert event.reply_to_text == "Item B: rotate keys"
    assert event.reply_to_message_id == "42"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_forum", "target_id", "explicit"),
    [
        pytest.param(True, 42, False, id="forum-topic-root"),
        pytest.param(True, 43, True, id="reply-inside-forum-topic"),
        pytest.param(False, 42, True, id="plain-group-reply"),
    ],
)
async def test_bodyless_reply_target_in_prompt(is_forum, target_id, explicit):
    from gateway.platforms.event import MessageType
    from tests.gateway.test_reply_to_injection import _make_runner

    # Telegram can put a forum topic root in reply_to_message on ordinary posts.
    msg = _make_message(reply_to_text="", reply_to_id=target_id)
    msg.chat.type = "supergroup"
    msg.chat.is_forum = is_forum
    msg.message_thread_id = 42
    event = _make_adapter()._build_message_event(msg, MessageType.TEXT)
    prepared = await _make_runner()._prepare_inbound_message_text(
        event=event, source=event.source, history=[],
    )

    assert event.source.thread_id == ("42" if is_forum else None)
    assert event.reply_to_message_id == str(target_id)
    assert event.reply_to_text is None
    assert event.reply_to_context_explicit is explicit
    assert prepared.endswith(msg.text)
    if explicit:
        assert prepared.startswith(f"[Reply target message_id: {target_id}]\n\n")
    else:
        assert "[Reply target message_id:" not in prepared


@pytest.mark.parametrize(
    ("text_target", "photo_target", "explicit"),
    [
        pytest.param(42, None, False, id="carry-routing-anchor"),
        pytest.param(43, 42, True, id="prefer-reply-over-routing-anchor"),
    ],
)
def test_text_photo_pairing_preserves_reply_intent(text_target, photo_target, explicit):
    from gateway.platforms.event import MessageType
    from plugins.platforms.telegram.telegram_text_photo_pairing import (
        absorb_claimed_text,
        claim_pending_text,
    )

    adapter = _make_adapter()
    text = _make_message(reply_to_text="", reply_to_id=text_target)
    photo = _make_message(reply_to_text="" if photo_target else None, reply_to_id=photo_target)
    photo.message_id = 1002
    photo.photo = [SimpleNamespace()]
    photo.text = ""
    for msg in (text, photo):
        msg.chat.type = "supergroup"
        msg.chat.is_forum = True
        msg.message_thread_id = 42
    pending = adapter._build_message_event(text, MessageType.TEXT)
    event = adapter._build_message_event(photo, MessageType.PHOTO)
    adapter._pending_text_batches[adapter._text_batch_key(pending)] = pending

    claim_pending_text(adapter, photo, event)
    absorb_claimed_text(adapter, photo, event)

    assert event.text == text.text
    assert event.reply_to_message_id == str(text_target)
    assert event.reply_to_context_explicit is explicit


def _text_link(offset, length, url):
    return SimpleNamespace(type="text_link", offset=offset, length=length, url=url)


def test_hidden_link_in_replied_to_text_is_inlined():
    """A reply to a message whose link sits behind its anchor text still carries the URL."""
    from gateway.platforms.event import MessageType

    msg = _make_message(
        text="summarize the linked article",
        reply_to_text="New post: Read the full report here",
        reply_to_entities=[_text_link(19, 11, "https://example.com/report-2026")],
    )

    event = _make_adapter()._build_message_event(msg, MessageType.TEXT)

    assert event.reply_to_text == (
        "New post: Read the full report (https://example.com/report-2026) here"
    )


def test_hidden_link_in_replied_to_caption_is_inlined():
    from gateway.platforms.event import MessageType

    msg = _make_message(
        text="what is this?",
        reply_to_caption="Chart from the dashboard",
        reply_to_caption_entities=[_text_link(15, 9, "https://example.com/dash")],
    )

    event = _make_adapter()._build_message_event(msg, MessageType.TEXT)

    assert event.reply_to_text == "Chart from the dashboard (https://example.com/dash)"


def test_hidden_link_in_native_quote_is_inlined():
    """Quotes keep no ``text_link`` entities, so the link comes from the replied-to message."""
    from gateway.platforms.event import MessageType

    msg = _make_message(
        text="open this one",
        reply_to_text="Links: the docs and the changelog",
        reply_to_entities=[
            _text_link(11, 4, "https://example.com/docs"),
            _text_link(24, 9, "https://example.com/changes"),
        ],
        quote_text="the changelog",
        quote_position=20,
    )

    event = _make_adapter()._build_message_event(msg, MessageType.TEXT)

    assert event.reply_to_text == "the changelog (https://example.com/changes)"


def test_native_quote_at_a_mismatched_position_is_left_as_quoted():
    """``position`` is approximate; links are only mapped where the quote matches exactly."""
    from gateway.platforms.event import MessageType

    msg = _make_message(
        text="open this one",
        reply_to_text="Links: the docs and the changelog",
        reply_to_entities=[_text_link(24, 9, "https://example.com/changes")],
        quote_text="the changelog",
        quote_position=18,
    )

    event = _make_adapter()._build_message_event(msg, MessageType.TEXT)

    assert event.reply_to_text == "the changelog"


def test_quote_from_rich_message_uses_only_the_selected_rich_texts():
    """Bot API 10.4: a quote chosen from a rich message has empty ``text`` and the selection in ``rich_texts``
    (kept in ``api_kwargs`` by PTB). A line quoted from a cron report still carries the report's header."""
    from types import MappingProxyType

    from gateway.platforms.event import MessageType

    def quoted(first_line):
        msg = _make_message(text="mark this one as done", reply_to_text="")
        msg.reply_to_message.api_kwargs = {"rich_message": {"blocks": [
            {"type": "paragraph", "text": first_line},
            {"type": "paragraph", "text": [{"type": "bold", "text": "Item B"}, ": rotate keys"]}]}}
        msg.quote = SimpleNamespace(text="", position=19, api_kwargs=MappingProxyType({
            "rich_texts": [[{"type": "bold", "text": "Item B"}, ": rotate keys"]]}))
        return _make_adapter()._build_message_event(msg, MessageType.TEXT).reply_to_text

    assert quoted("Item A: deploy fix") == "Item B: rotate keys"
    assert quoted("Cronjob Response: ops") == "Cronjob Response: ops\n…\nItem B: rotate keys"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["text", "photo", "album"])
@pytest.mark.parametrize(("targets", "batches", "flush_primary"), [
    pytest.param((42, 43), ((43, (1, 2)),), False, id="topic-root"),
    pytest.param((43, 43), ((43, (1, 2)),), False, id="same-reply"),
    pytest.param((43, 44), ((43, (1,)), (44, (2,))), False, id="different-replies"),
    pytest.param((43, 44, 44, 42, 45), ((43, (1,)), (44, (2, 3, 4)), (45, (5,))), True, id="continue-after-flush"),
])
async def test_topic_batch_preserves_explicit_reply_context(kind, targets, batches, flush_primary):
    from gateway.platforms.event import MessageType
    from gateway.run import GatewayRunner

    adapter = _make_adapter()
    adapter.handle_message = AsyncMock()
    adapter._text_batch_delay_seconds = adapter._media_batch_delay_seconds = 0
    adapter.config.extra["media_group_wait_seconds"] = 0
    tasks = {
        "text": adapter._pending_text_batch_tasks,
        "photo": adapter._pending_photo_batch_tasks,
        "album": adapter._media_group_tasks,
    }[kind]
    release_split = asyncio.Event()
    flush = adapter._flush_buffered

    async def hold_split_until_primary_flushes(pending, task_map, key, *args, **kwargs):
        if pending[key].reply_to_message_id != "43":
            await release_split.wait()
        await flush(pending, task_map, key, *args, **kwargs)

    if flush_primary:
        adapter._flush_buffered = hold_split_until_primary_flushes
    for index, target in enumerate(targets, 1):
        msg = _make_message(text=f"part {index}", reply_to_text="", reply_to_id=target)
        msg.message_id = 1000 + index
        msg.is_topic_message, msg.message_thread_id = True, 42
        event = adapter._build_message_event(msg, MessageType.TEXT if kind == "text" else MessageType.PHOTO)
        if kind == "text":
            event.typed_text = f"typed {index}"
            adapter._enqueue_text_event(event)
        else:
            event.media_urls = [f"/tmp/part-{index}.jpg"]
            event.media_types = ["image/jpeg"]
            if kind == "album":
                msg.media_group_id = "album"
            await adapter._route_photo_event(msg, event)
        if flush_primary and index == 2:
            await asyncio.wait_for(next(iter(tasks.values())), timeout=2)
            adapter.handle_message.assert_awaited_once()
    release_split.set()
    await asyncio.wait_for(asyncio.gather(*tasks.values()), timeout=2)

    dispatched = [call.args[0] for call in adapter.handle_message.await_args_list]
    assert len(dispatched) == len(batches)
    for batch, (target, parts) in zip(dispatched, batches, strict=True):
        prepared = GatewayRunner._prepend_inbound_reply_context(batch, batch.source, batch.text)
        marker, _, body = prepared.partition("\n\n")
        assert marker == f"[Reply target message_id: {target}]"
        assert [line for line in body.splitlines() if line] == [f"part {i}" for i in parts]
        if kind == "text":
            assert batch.typed_text == "\n".join(f"typed {i}" for i in parts)
        else:
            assert batch.media_urls == [f"/tmp/part-{i}.jpg" for i in parts]


@pytest.mark.asyncio
async def test_short_reply_cannot_overtake_a_near_split_reply():
    from gateway.platforms.event import MessageType

    adapter = _make_adapter()
    adapter.handle_message = AsyncMock()
    adapter._text_batch_split_delay_seconds = 0.03
    adapter._text_batch_delay_seconds = 0
    for target, text in [(43, "x" * adapter._SPLIT_THRESHOLD), (44, "next")]:
        msg = _make_message(text=text, reply_to_text="", reply_to_id=target)
        msg.is_topic_message, msg.message_thread_id = True, 42
        adapter._enqueue_text_event(adapter._build_message_event(msg, MessageType.TEXT))
    await asyncio.wait_for(asyncio.gather(*adapter._pending_text_batch_tasks.values()), timeout=2)
    assert [c.args[0].reply_to_message_id for c in adapter.handle_message.await_args_list] == ["43", "44"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["text", "photo", "album"])
@pytest.mark.parametrize("disconnect", [False, True])
async def test_reply_dispatch_waits_for_first_topic_lookup(kind, monkeypatch, disconnect):
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.platforms.event import MessageType
    from tests.waiting import async_wait_until

    adapter = _make_adapter()
    adapter._text_batch_delay_seconds = adapter._media_batch_delay_seconds = 0
    adapter.config.extra["media_group_wait_seconds"] = 0
    started, release = asyncio.Event(), asyncio.Event()

    async def lookup(source):
        if not started.is_set():
            started.set()
            await release.wait()

    adapter.set_topic_transfer_fn(lookup)
    delivered = AsyncMock()
    monkeypatch.setattr(BasePlatformAdapter, "handle_message", delivered)
    for target in (43, 44):
        msg = _make_message(reply_to_text="quoted", reply_to_id=target)
        msg.message_id = 1000 + target
        if kind == "text":
            adapter._enqueue_text_event(adapter._build_message_event(msg, MessageType.TEXT))
        else:
            msg.media_group_id = "album" if kind == "album" else None
            event = adapter._build_message_event(msg, MessageType.PHOTO)
            event.media_urls = [f"{target}.jpg"]
            await adapter._route_photo_event(msg, event)

    tasks = {"text": adapter._pending_text_batch_tasks, "photo": adapter._pending_photo_batch_tasks,
             "album": adapter._media_group_tasks}[kind]
    flushes = list(tasks.values())
    await asyncio.wait_for(started.wait(), timeout=3)
    await async_wait_until(lambda: not tasks, what="both replies ready for dispatch")
    if disconnect:
        adapter._mark_disconnected()
        await adapter._cancel_pending_delivery_tasks()
        release.set()
        await asyncio.gather(*flushes, return_exceptions=True)
        delivered.assert_not_awaited()
        assert [event.reply_to_message_id for event in adapter._held_inbound_events] == ["43", "44"]
        return
    release.set()
    await asyncio.wait_for(asyncio.gather(*flushes), timeout=3)
    assert [call.args[0].reply_to_message_id for call in delivered.await_args_list] == ["43", "44"]
