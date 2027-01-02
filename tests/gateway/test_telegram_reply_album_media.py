"""Regression tests for replying to a Telegram album (media_group_id) (#181503)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import CachedMedia, SessionSource
from gateway.platforms.event import MessageEvent, MessageType
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_media_group import (
    MAX_REMEMBERED_ALBUMS,
    clear_album_history,
    lookup_album_members,
    queue_media_group_event,
    record_observed_album_media,
)


def _make_adapter():
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token", extra={}))
    adapter.MEDIA_GROUP_WAIT_SECONDS = 60
    adapter._note_arrival = lambda _event: None
    adapter._should_drop_delayed_delivery = lambda: False
    adapter._accept_update = lambda: None
    adapter._merge_into_pending = lambda _pending, key, _event: key
    return adapter


def _album_event(chat_id: str, msg_id: str, media_group_id: str, path: str, mime: str = "image/jpeg"):
    chat = SimpleNamespace(id=int(chat_id), type="private", title=None, full_name="Alice")
    raw_msg = SimpleNamespace(message_id=int(msg_id), chat=chat, media_group_id=media_group_id, photo=[object()])
    return MessageEvent(
        text="",
        message_type=MessageType.PHOTO,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="dm", user_id="42"),
        message_id=msg_id,
        raw_message=raw_msg,
        media_urls=[path],
        media_types=[mime],
    )


def _reply_msg(chat_id: str, reply_to_id: str, media_group_id: str | None = None, text: str = "describe these"):
    chat = SimpleNamespace(id=int(chat_id), type="private", title=None, full_name="Alice")
    reply_to = SimpleNamespace(
        message_id=int(reply_to_id),
        chat=chat,
        media_group_id=media_group_id,
        photo=[object()],
        video=None,
        voice=None,
        audio=None,
        document=None,
    )
    msg = SimpleNamespace(chat=chat, message_id=999, reply_to_message=reply_to)
    event = MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="dm", user_id="42"),
        message_id="999",
    )
    return msg, event


@pytest.mark.asyncio
async def test_reply_to_album_attaches_all_cached_photos_in_order(tmp_path):
    adapter = _make_adapter()
    files = []
    for i in range(3):
        f = tmp_path / f"photo_{i}.jpg"
        f.write_bytes(f"img-{i}".encode())
        files.append(str(f))
        await queue_media_group_event(adapter, "mg-1", _album_event("111", str(10 + i), "mg-1", str(f)))

    for target_id in ("10", "12"):
        msg, event = _reply_msg("111", target_id, media_group_id="mg-1")
        adapter._download_observed_media = AsyncMock(side_effect=AssertionError("should reuse cached album files"))
        await adapter._cache_replied_media(msg, event)
        assert event.media_urls == files
        assert event.media_types == ["image/jpeg", "image/jpeg", "image/jpeg"]
        assert event.message_type == MessageType.PHOTO
        assert all(event.media_origin[p] == "quoted" for p in files)
        assert event.typed_text == "describe these"

    for task in list(adapter._media_group_tasks.values()):
        task.cancel()


@pytest.mark.asyncio
async def test_reply_to_album_missing_media_group_id_uses_reverse_index(tmp_path):
    adapter = _make_adapter()
    p1, p2 = tmp_path / "doc1.png", tmp_path / "doc2.pdf"
    p1.write_bytes(b"png")
    p2.write_bytes(b"pdf")
    await queue_media_group_event(adapter, "mg-mixed", _album_event("111", "21", "mg-mixed", str(p1), "image/png"))
    await queue_media_group_event(adapter, "mg-mixed", _album_event("111", "22", "mg-mixed", str(p2), "application/pdf"))

    msg, event = _reply_msg("111", "22", media_group_id=None)
    adapter._download_observed_media = AsyncMock(side_effect=AssertionError("should resolve album via reverse index"))
    await adapter._cache_replied_media(msg, event)

    assert event.media_urls == [str(p1), str(p2)]
    assert event.media_types == ["image/png", "application/pdf"]
    for task in list(adapter._media_group_tasks.values()):
        task.cancel()


@pytest.mark.asyncio
async def test_reply_to_album_redownloads_evicted_sibling_file(tmp_path):
    adapter = _make_adapter()
    p1, p2 = tmp_path / "a.jpg", tmp_path / "b.jpg"
    p1.write_bytes(b"a")
    p2.write_bytes(b"b")
    await queue_media_group_event(adapter, "mg-redl", _album_event("111", "31", "mg-redl", str(p1)))
    await queue_media_group_event(adapter, "mg-redl", _album_event("111", "32", "mg-redl", str(p2)))
    p2.unlink()

    redownloaded_path = tmp_path / "b_new.jpg"
    redownloaded_path.write_bytes(b"b2")
    dl = AsyncMock(return_value=("ok", CachedMedia(str(redownloaded_path), "image/jpeg", "image", "b_new.jpg")))
    adapter._download_observed_media = dl

    msg, event = _reply_msg("111", "31", media_group_id="mg-redl")
    await adapter._cache_replied_media(msg, event)

    assert event.media_urls == [str(p1), str(redownloaded_path)]
    assert dl.await_count == 1
    assert dl.await_args.args[0].message_id == 32
    for task in list(adapter._media_group_tasks.values()):
        task.cancel()


@pytest.mark.asyncio
async def test_album_history_isolated_by_chat_id(tmp_path):
    adapter = _make_adapter()
    p_a1, p_a2, p_b1, p_b2 = [tmp_path / f"{n}.jpg" for n in ("a1", "a2", "b1", "b2")]
    for p in (p_a1, p_a2, p_b1, p_b2):
        p.write_bytes(b"x")
    await queue_media_group_event(adapter, "same-mg", _album_event("111", "10", "same-mg", str(p_a1)))
    await queue_media_group_event(adapter, "same-mg", _album_event("111", "11", "same-mg", str(p_a2)))
    await queue_media_group_event(adapter, "same-mg", _album_event("222", "10", "same-mg", str(p_b1)))
    await queue_media_group_event(adapter, "same-mg", _album_event("222", "11", "same-mg", str(p_b2)))

    msg, event = _reply_msg("111", "10", media_group_id="same-mg")
    await adapter._cache_replied_media(msg, event)
    assert event.media_urls == [str(p_a1), str(p_a2)]
    for task in list(adapter._media_group_tasks.values()):
        task.cancel()


@pytest.mark.asyncio
async def test_observed_album_items_are_remembered_for_reply(tmp_path):
    adapter = _make_adapter()
    p1, p2 = tmp_path / "obs1.jpg", tmp_path / "obs2.jpg"
    p1.write_bytes(b"1")
    p2.write_bytes(b"2")
    chat = SimpleNamespace(id=555, type="supergroup", title="Grp", full_name=None)
    for mid, path in ((51, str(p1)), (52, str(p2))):
        m = SimpleNamespace(message_id=mid, chat=chat, media_group_id="obs-mg", photo=[object()])
        record_observed_album_media(adapter, m, CachedMedia(path, "image/jpeg", "image", f"{mid}.jpg"))

    msg, event = _reply_msg("555", "51", media_group_id="obs-mg")
    await adapter._cache_replied_media(msg, event)
    assert event.media_urls == [str(p1), str(p2)]


@pytest.mark.asyncio
async def test_reply_to_album_item_missing_from_history_downloads_reply_and_keeps_siblings(tmp_path):
    adapter = _make_adapter()
    p1 = tmp_path / "cached_sibling.jpg"
    p1.write_bytes(b"sibling")
    await queue_media_group_event(adapter, "mg-partial", _album_event("111", "42", "mg-partial", str(p1)))

    recovered = tmp_path / "recovered_first.jpg"
    recovered.write_bytes(b"first")
    dl = AsyncMock(return_value=("ok", CachedMedia(str(recovered), "image/jpeg", "image", "recovered_first.jpg")))
    adapter._download_observed_media = dl

    msg, event = _reply_msg("111", "41", media_group_id="mg-partial")
    await adapter._cache_replied_media(msg, event)

    assert event.media_urls == [str(recovered), str(p1)]
    assert dl.await_count == 1
    assert dl.await_args.args[0].message_id == 41
    for task in list(adapter._media_group_tasks.values()):
        task.cancel()


@pytest.mark.asyncio
async def test_single_photo_reply_keeps_single_download_path(tmp_path):
    adapter = _make_adapter()
    p = tmp_path / "solo.jpg"
    p.write_bytes(b"solo")
    adapter._download_observed_media = AsyncMock(
        return_value=("ok", CachedMedia(str(p), "image/jpeg", "image", "solo.jpg"))
    )
    msg, event = _reply_msg("111", "77", media_group_id=None)
    await adapter._cache_replied_media(msg, event)
    assert event.media_urls == [str(p)]
    assert adapter._download_observed_media.await_count == 1


def test_album_history_eviction_and_clear(tmp_path):
    adapter = _make_adapter()
    for i in range(MAX_REMEMBERED_ALBUMS + 10):
        chat = SimpleNamespace(id=100, type="private")
        m = SimpleNamespace(message_id=i + 1, chat=chat, media_group_id=f"mg-{i}", photo=[object()])
        record_observed_album_media(adapter, m, CachedMedia(str(tmp_path / f"{i}.jpg"), "image/jpeg", "image", f"{i}.jpg"))

    assert lookup_album_members(adapter, "100", "1", "mg-0") == []
    assert ("100", "1") not in adapter._telegram_album_message_index
    assert len(lookup_album_members(adapter, "100", str(MAX_REMEMBERED_ALBUMS + 10))) == 1

    clear_album_history(adapter)
    assert lookup_album_members(adapter, "100", str(MAX_REMEMBERED_ALBUMS + 10)) == []
    assert adapter._telegram_album_message_index == {}
