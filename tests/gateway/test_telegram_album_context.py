"""Album items under require_mention: an addressed album (or a reply to one item) carries every item.

Telegram sends an album as one message per item with the caption on a single item; the mention gate
used to judge each item alone, so the agent only ever saw the addressed/replied-to file.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from plugins.platforms.telegram.telegram_album_mention import TRIGGERED_ALBUM_TTL_SECONDS, RecentAlbumItems
from plugins.platforms.telegram.telegram_text_photo_pairing import wait_text_flush
from tests.gateway.test_telegram_group_gating import _group_message, _make_adapter, _mention_entity


def _album_doc(message_id, *, caption=None, mention=False, media_group_id="album-1", reply_to=None):
    msg = _group_message(
        text=None, caption=caption, caption_entities=[_mention_entity(caption)] if mention else None)
    msg.message_id = message_id
    msg.media_group_id = media_group_id
    msg.document = SimpleNamespace(file_name=f"file-{message_id}.pdf", mime_type="application/pdf", file_size=10)
    for attr in ("photo", "video", "audio", "voice", "sticker"):
        setattr(msg, attr, None)
    msg.reply_to_message = reply_to
    return msg


def _media_adapter():
    adapter = _make_adapter(require_mention=True)
    queued = []

    async def _fake_cache_document(msg, event):
        event.media_urls.append(f"/cache/{msg.document.file_name}")
        event.media_types.append("application/pdf")
        return False

    async def _fake_queue(media_group_id, event):
        queued.append((media_group_id, event))

    adapter._cache_inbound_document = _fake_cache_document
    adapter._queue_media_group_event = _fake_queue
    adapter.handle_message = AsyncMock()
    return adapter, queued


def _update(msg, update_id=1):
    return SimpleNamespace(message=msg, update_id=update_id, effective_message=msg)


def test_album_caption_mention_pulls_in_earlier_unaddressed_item():
    async def _run():
        adapter, queued = _media_adapter()
        await adapter._handle_media_message(_update(_album_doc(500), 1), None)
        assert queued == []
        await adapter._handle_media_message(
            _update(_album_doc(501, caption="@hermes_bot preencha", mention=True), 2), None)
        assert [event.media_urls for _gid, event in queued] == [["/cache/file-500.pdf"], ["/cache/file-501.pdf"]]
        assert {gid for gid, _event in queued} == {"album-1"}

    asyncio.run(_run())


def test_album_items_after_the_addressed_one_bypass_the_gate():
    async def _run():
        adapter, queued = _media_adapter()
        await adapter._handle_media_message(
            _update(_album_doc(600, caption="@hermes_bot olha", mention=True, media_group_id="album-2"), 1), None)
        await adapter._handle_media_message(_update(_album_doc(601, media_group_id="album-2"), 2), None)
        assert [event.media_urls[0] for _gid, event in queued] == ["/cache/file-600.pdf", "/cache/file-601.pdf"]

    asyncio.run(_run())


def test_unaddressed_album_stays_dropped():
    async def _run():
        adapter, queued = _media_adapter()
        await adapter._handle_media_message(_update(_album_doc(700, media_group_id="album-3"), 1), None)
        await adapter._handle_media_message(_update(_album_doc(701, caption="sem menção", media_group_id="album-3"), 2), None)
        assert queued == []
        adapter.handle_message.assert_not_awaited()

    asyncio.run(_run())


def test_reply_to_one_album_item_attaches_the_others_and_their_caption():
    async def _run():
        adapter, _queued = _media_adapter()
        pdf = _album_doc(332)
        docx = _album_doc(333, caption="Preencha a etiqueta de envio")
        docx.document = SimpleNamespace(file_name="ETIQUETA.docx", mime_type="application/msword", file_size=10)
        await adapter._handle_media_message(_update(pdf, 1), None)
        await adapter._handle_media_message(_update(docx, 2), None)

        async def _fake_download(msg, what):
            name = msg.document.file_name
            return "ok", SimpleNamespace(
                path=f"/cache/{name}", media_type="application/octet-stream", kind="document", display_name=name)

        adapter._download_observed_media = _fake_download
        # Bot API reply_to_message is a fresh copy; media_group_id may be absent on it.
        quoted = _album_doc(332, media_group_id=None)
        trigger = _group_message("@hermes_bot", entities=[_mention_entity("@hermes_bot")])
        trigger.reply_to_message = quoted
        event = MessageEvent(
            text="", message_type=MessageType.TEXT,
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group"))
        await adapter._cache_replied_media(trigger, event)

        assert event.media_urls == ["/cache/file-332.pdf", "/cache/ETIQUETA.docx"]
        assert "Same album as the replied-to message" in event.text
        assert "Preencha a etiqueta de envio" in event.text

    asyncio.run(_run())


def test_recent_album_items_expire_and_cap():
    now = [0.0]
    items = RecentAlbumItems(ttl=10, max_entries=2, triggered_ttl=5, clock=lambda: now[0])
    for mid in (1, 2, 3):
        items.remember("-100", SimpleNamespace(message_id=mid, media_group_id="g"))
    assert [m.message_id for m, _ in items.siblings("-100", "g")] == [2, 3]
    assert items.mark_triggered("-100", "g") is True
    assert items.mark_triggered("-100", "g") is False
    now[0] = 11
    assert items.siblings("-100", "g") == []
    assert items.is_triggered("-100", "g") is False


def test_reused_album_id_after_the_window_needs_its_own_mention():
    async def _run():
        adapter, queued = _media_adapter()
        now = [0.0]
        adapter._recent_album_items = RecentAlbumItems(clock=lambda: now[0])
        await adapter._handle_media_message(_update(_album_doc(800, caption="@hermes_bot olha", mention=True), 1), None)
        now[0] = TRIGGERED_ALBUM_TTL_SECONDS + 1
        await adapter._handle_media_message(_update(_album_doc(900), 2), None)
        assert [event.media_urls for _gid, event in queued] == [["/cache/file-800.pdf"]]

    asyncio.run(_run())


def test_unauthorized_item_never_joins_an_addressed_album():
    async def _run():
        adapter, queued = _media_adapter()
        adapter._is_user_authorized_from_message = lambda msg: msg.from_user.id == 111
        before, after = _album_doc(850), _album_doc(852)
        before.from_user = after.from_user = SimpleNamespace(id=222, full_name="Mallory", first_name="Mallory")
        await adapter._handle_media_message(_update(before, 1), None)
        await adapter._handle_media_message(_update(_album_doc(851, caption="@hermes_bot olha", mention=True), 2), None)
        await adapter._handle_media_message(_update(after, 3), None)
        assert [event.media_urls for _gid, event in queued] == [["/cache/file-851.pdf"]]

    asyncio.run(_run())


def test_recovered_item_releases_the_text_it_claimed():
    """A recovered item that ends without joining a turn must not hold the user's pending text."""
    async def _run():
        adapter, _queued = _media_adapter()

        async def _handled_elsewhere(msg, event):
            return True

        adapter._cache_inbound_document = _handled_elsewhere
        text = adapter._build_message_event(_group_message("@hermes_bot olha"), MessageType.TEXT)
        key = adapter._text_batch_key(text)
        adapter._pending_text_batches[key] = text
        await adapter._handle_media_message(_update(_album_doc(870), 1), None)
        await adapter._handle_media_message(_update(_album_doc(871, caption="@hermes_bot", mention=True), 2), None)
        await asyncio.wait_for(wait_text_flush(adapter, key, 0), timeout=1)

    asyncio.run(_run())
