"""A Telegram photo or album followed shortly by a text question reaches the agent as one turn.

Mirror of ``test_text_then_photo_one_turn.py`` (#33270): when a user shares a screenshot/album
first and sends their question right after, the photo burst (0.8 s) or album (1.5 s) buffer used
to outlast the short text quiet period (0.18 s), causing the text to start Turn 1 without the
image and the image to queue into Turn 2. Driven through real TelegramAdapter handlers.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageType
from gateway.session_envelope import _media_clause
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.gateway.test_telegram_documents import _make_document, _make_file_obj, _make_message, _make_photo
from tests.plugins.platforms.telegram.test_text_then_photo_one_turn import _slow_photo, _text, _topic_mode_rig, _update
from tests.waiting import async_wait_until


def _adapter(*, burst_delay: float = 0.5, album_delay: float = 0.5) -> TelegramAdapter:
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={"media_group_wait_seconds": album_delay}))
    adapter.handle_message = AsyncMock()
    adapter._is_callback_user_authorized = lambda user_id, **_kw: True
    adapter._media_batch_delay_seconds = burst_delay
    return adapter


def _photo_msg(
    name: str = "p1",
    *,
    user_id: int = 1,
    caption: str | None = None,
    media_group_id: str | None = None,
    thread_id: int | None = None,
    chat_id: int = 100,
    message_id: int = 10,
):
    msg = _make_message(photo=[_make_photo(_make_file_obj(name.encode()))], caption=caption, media_group_id=media_group_id)
    msg.from_user.id = user_id
    msg.from_user.first_name = f"User{user_id}"
    msg.chat.id = chat_id
    msg.chat_id = chat_id
    msg.message_id = message_id
    msg.message_thread_id = thread_id
    msg.reply_to_message = None
    msg.quote = None
    return msg


def _text_msg(
    text: str,
    *,
    user_id: int = 1,
    thread_id: int | None = None,
    chat_id: int = 100,
    message_id: int = 11,
):
    msg = _text(text, user_id=user_id)
    msg.from_user.first_name = f"User{user_id}"
    msg.chat.id = chat_id
    msg.chat_id = chat_id
    msg.message_id = message_id
    msg.message_thread_id = thread_id
    msg.quote = None
    return msg


async def _wait_buffers_empty(adapter: TelegramAdapter, timeout: float = 5.0) -> None:
    await async_wait_until(
        lambda: not (
            adapter._pending_text_batches
            or adapter._pending_photo_batches
            or adapter._media_group_events
            or adapter._pending_text_batch_tasks
            or adapter._pending_photo_batch_tasks
            or adapter._media_group_tasks
        ),
        timeout=timeout,
    )


# --- A. Photo-then-text & photo bursts ---


@pytest.mark.asyncio
async def test_uncaptioned_photo_then_short_text_is_one_turn():
    """Core race: burst delay (0.5 s) > short text delay (0.18 s), yet both arrive as one turn."""
    adapter = _adapter(burst_delay=0.5)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("What is this?")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/p1.jpg"]
    assert events[0].text == "What is this?"
    assert events[0].message_type == MessageType.PHOTO
    assert _media_clause(events[0]) is None


@pytest.mark.asyncio
async def test_captioned_photo_then_followup_text_preserves_chronological_order():
    """Production incident shape: captioned screenshot + 89-char question sent 18 ms later."""
    adapter = _adapter(burst_delay=0.5)
    caption = "Screenshot (Dec 19, 2026 12:08:57)"
    question = "Ca a du être installé automatiquement par Google ou mise à jour. Comment est-ce utilisé ?"
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/shot.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("shot", caption=caption)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg(question)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/shot.jpg"]
    assert events[0].text == f"{caption}\n\n{question}"


@pytest.mark.asyncio
@pytest.mark.parametrize("caption", ["/stop", "/model", "/c1a", "/goal extract table", "restart gateway"])
async def test_photo_with_command_caption_does_not_absorb_followup_text(caption):
    """Any command-bearing caption stays isolated from follow-up prose so command args are never corrupted."""
    adapter = _adapter(burst_delay=0.4)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1", caption=caption)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("separate follow-up")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [
        ("separate follow-up", []),
        (caption, ["/tmp/p1.jpg"]),
    ]


@pytest.mark.asyncio
async def test_edited_photo_does_not_absorb_followup_text():
    from datetime import UTC, datetime

    adapter = _adapter(burst_delay=0.45)
    edited_photo = _photo_msg("p1", caption="Edited caption")
    edited_photo.edit_date = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
    edited_update = SimpleNamespace(
        update_id=2, message=None, edited_message=edited_photo, effective_message=edited_photo,
        channel_post=None, edited_channel_post=None, business_message=None, edited_business_message=None,
    )
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(edited_update, MagicMock())
        await adapter._handle_text_message(_update(_text_msg("New question")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [
        ("New question", []),
        ("Edited caption", ["/tmp/p1.jpg"]),
    ]


@pytest.mark.asyncio
async def test_older_buffered_photo_does_not_steal_text_for_newer_inflight_photo():
    """Photo A buffered in album A; newer photo B (album B) is downloading; text T arrives -> T pairs with B, not A."""
    adapter = _adapter(album_delay=0.25)
    release_b = asyncio.Event()
    photo_b = _slow_photo(release_b, user_id=1)
    photo_b.media_group_id = "album-b"
    photo_b.message_id = 20
    photo_b.quote = None
    with patch(
        "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
        new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
    ):
        await adapter._handle_media_message(_update(_photo_msg("a", media_group_id="album-a", message_id=10)), MagicMock())
        task_b = asyncio.create_task(adapter._handle_media_message(_update(photo_b), MagicMock()))
        await asyncio.sleep(0.02)  # health: allow HX013 -- let album-b register as in-flight before text T arrives
        await adapter._handle_text_message(_update(_text_msg("Question for B", message_id=21)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)
        release_b.set()
        await task_b
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [
        ("", ["/tmp/a.jpg"]),
        ("Question for B", ["/tmp/post.jpg"]),
    ]


@pytest.mark.asyncio
async def test_reverse_download_order_pairs_text_with_newer_buffered_photo():
    """Photo A starts downloading (slow); newer photo B finishes first into buffer; text T arrives -> T pairs with B."""
    adapter = _adapter(album_delay=0.3)
    release_a = asyncio.Event()
    photo_a = _slow_photo(release_a, user_id=1)
    photo_a.media_group_id = "album-a"
    photo_a.message_id = 10
    photo_a.quote = None
    with patch(
        "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
        new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
    ):
        task_a = asyncio.create_task(adapter._handle_media_message(_update(photo_a), MagicMock()))
        await asyncio.sleep(0.02)  # health: allow HX013 -- ensure A registers in-flight before B arrives
        await adapter._handle_media_message(_update(_photo_msg("b", media_group_id="album-b", message_id=20)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("For newer B", message_id=21)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)
        release_a.set()
        await task_a
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [
        ("For newer B", ["/tmp/b.jpg"]),
        ("", ["/tmp/post.jpg"]),
    ]


@pytest.mark.asyncio
async def test_text_timeout_does_not_fall_back_to_older_buffered_album(monkeypatch):
    """If CLAIM_MAX_WAIT_SECONDS expires while newer photo B is still downloading, text T must NOT fold into older album A."""
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    monkeypatch.setattr(pairing, "CLAIM_MAX_WAIT_SECONDS", 0.12)
    adapter = _adapter(album_delay=0.6)
    release_b = asyncio.Event()
    photo_b = _slow_photo(release_b, user_id=1)
    photo_b.media_group_id = "album-b"
    photo_b.message_id = 20
    photo_b.quote = None
    with patch(
        "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
        new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
    ):
        await adapter._handle_media_message(_update(_photo_msg("a", media_group_id="album-a", message_id=10)), MagicMock())
        task_b = asyncio.create_task(adapter._handle_media_message(_update(photo_b), MagicMock()))
        await asyncio.sleep(0.02)  # health: allow HX013 -- ensure B registers in-flight before text T arrives
        await adapter._handle_text_message(_update(_text_msg("For B not A", message_id=21)), MagicMock())
        # T times out waiting for B (0.12 s) while A is still buffered (0.6 s) -> T must flush solo, NOT into A!
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)
        assert adapter.handle_message.await_args_list[0].args[0].text == "For B not A"
        assert adapter.handle_message.await_args_list[0].args[0].media_urls == []
        release_b.set()
        await task_b
        await async_wait_until(lambda: adapter.handle_message.await_count >= 3, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert {tuple(e.media_urls): e.text for e in events} == {
        (): "For B not A",
        ("/tmp/a.jpg",): "",
        ("/tmp/post.jpg",): "",
    }


@pytest.mark.asyncio
async def test_newer_direct_document_beats_older_buffered_photo(tmp_path):
    """Photo A buffered; newer non-buffered document B arrives; text T arrives while B downloads -> T pairs with B."""
    adapter = _adapter(burst_delay=0.6)
    release_doc = asyncio.Event()
    file_obj = _make_file_obj(b"doc-body")

    async def slow_download():
        await release_doc.wait()
        return bytearray(b"doc-body")

    file_obj.download_as_bytearray = AsyncMock(side_effect=slow_download)
    doc_msg = _make_message(document=_make_document("spec.pdf", "application/pdf", 8, file_obj))
    doc_msg.from_user.id = 1
    doc_msg.message_id = 20
    doc_msg.reply_to_message = None
    doc_msg.quote = None

    async def _fake_cache(_data, *, filename, mime_type, **_kw):
        return SimpleNamespace(path=str(tmp_path / filename), media_type=mime_type, kind="document")

    with (
        patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/a.jpg")),
        patch("gateway.platforms.base.cache_media_bytes_async", new=AsyncMock(side_effect=_fake_cache)),
    ):
        await adapter._handle_media_message(_update(_photo_msg("a", message_id=10)), MagicMock())
        doc_task = asyncio.create_task(adapter._handle_media_message(_update(doc_msg), MagicMock()))
        await asyncio.sleep(0.02)  # health: allow HX013 -- let newer document register in-flight before text T
        await adapter._handle_text_message(_update(_text_msg("Check this PDF", message_id=21)), MagicMock())
        await asyncio.sleep(0.05)  # health: allow HX013 -- keep T pending when document finishes
        release_doc.set()
        await doc_task
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    pdf_ev = next(e for e in events if any(u.endswith("spec.pdf") for u in e.media_urls))
    photo_ev = next(e for e in events if e.media_urls == ["/tmp/a.jpg"])
    assert pdf_ev.text == "Check this PDF"
    assert photo_ev.text == ""


@pytest.mark.asyncio
async def test_reset_during_inflight_download_prevents_pairing_with_post_reset_text(tmp_path):
    """Pre-reset photo finishing after /new must NOT absorb post-reset text."""
    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.5
    bind("10")
    release = asyncio.Event()
    photo_msg = _slow_photo(release, user_id=1)
    photo_msg.quote = None
    try:
        with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/old.jpg")):
            photo_task = asyncio.create_task(adapter._handle_media_message(_update(photo_msg), MagicMock()))
            await asyncio.sleep(0.02)  # health: allow HX013 -- let pre-reset photo enter download before /new
            routed_pre = next(iter(adapter._pairing_inflight_media.values()))[1]
            adapter._discard_text_debounce(adapter._event_session_key(routed_pre))
            release.set()
            await photo_task
            await adapter._handle_text_message(_update(_text_msg("Post-reset question", message_id=22)), MagicMock())
            await async_wait_until(lambda: len(routed) >= 2, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert sorted(routed) == [("", "10", ["/tmp/old.jpg"]), ("Post-reset question", "10", [])]


@pytest.mark.asyncio
async def test_pre_reset_download_stays_invalidated_even_after_generation_eviction(tmp_path, monkeypatch):
    """Download at gen 0 -> reset -> unrelated resets evict session's gen -> download finishes -> STILL invalidated (-1)."""
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    monkeypatch.setattr(pairing, "_MAX_RESET_GENERATION_KEYS", 2)
    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.5
    bind("10")
    release = asyncio.Event()
    photo_msg = _slow_photo(release, user_id=1)
    photo_msg.quote = None
    try:
        with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/stale.jpg")):
            photo_task = asyncio.create_task(adapter._handle_media_message(_update(photo_msg), MagicMock()))
            await asyncio.sleep(0.02)  # health: allow HX013 -- let gen-0 photo enter download before reset
            routed_pre = next(iter(adapter._pairing_inflight_media.values()))[1]
            topic10_key = adapter._event_session_key(routed_pre)
            adapter._discard_text_debounce(topic10_key)
            for other in ("s-evict-1", "s-evict-2", "s-evict-3"):
                pairing.release_session_inflight_media(adapter, other)
            assert topic10_key not in pairing._reset_generations(adapter)
            release.set()
            await photo_task
            await adapter._handle_text_message(_update(_text_msg("Post-eviction text", message_id=23)), MagicMock())
            await async_wait_until(lambda: len(routed) >= 2, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert sorted(routed) == [("", "10", ["/tmp/stale.jpg"]), ("Post-eviction text", "10", [])]


@pytest.mark.asyncio
async def test_growing_burst_updates_media_rank_ahead_of_intervening_album():
    """Photo A -> album B -> Photo C (joins A's burst) -> text T: burst [A, C] has newest item C, so T joins [A, C]."""
    adapter = _adapter(burst_delay=0.6, album_delay=0.6)
    with patch(
        "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
        new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
    ):
        await adapter._handle_media_message(_update(_photo_msg("a", message_id=10)), MagicMock())
        await adapter._handle_media_message(_update(_photo_msg("b", media_group_id="alb-b", message_id=11)), MagicMock())
        await adapter._handle_media_message(_update(_photo_msg("c", message_id=12)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("For burst A+C", message_id=13)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert {tuple(e.media_urls): e.text for e in events} == {
        ("/tmp/b.jpg",): "",
        ("/tmp/a.jpg", "/tmp/c.jpg"): "For burst A+C",
    }


@pytest.mark.asyncio
async def test_pre_reset_inflight_photo_cannot_merge_into_post_reset_photo_burst(tmp_path):
    """Pre-reset photo finishing after /new and after a post-reset photo must NOT merge into the post-reset burst."""
    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.5
    bind("10")
    release_old = asyncio.Event()
    old_photo = _slow_photo(release_old, user_id=1)
    old_photo.message_id = 10
    old_photo.quote = None
    try:
        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
        ):
            old_task = asyncio.create_task(adapter._handle_media_message(_update(old_photo), MagicMock()))
            await asyncio.sleep(0.02)  # health: allow HX013 -- let pre-reset photo enter download before /new
            pre_ev = next(iter(adapter._pairing_inflight_media.values()))[1]
            adapter._discard_text_debounce(adapter._event_session_key(pre_ev))
            await adapter._handle_media_message(_update(_photo_msg("fresh", message_id=20)), MagicMock())
            release_old.set()
            await old_task
            await adapter._handle_text_message(_update(_text_msg("For fresh only", message_id=21)), MagicMock())
            await async_wait_until(lambda: len(routed) >= 2, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert sorted(routed) == [("", "10", ["/tmp/post.jpg"]), ("For fresh only", "10", ["/tmp/fresh.jpg"])]


@pytest.mark.asyncio
async def test_newer_direct_document_blocks_split_text_from_falling_back_to_older_album(tmp_path):
    """Older album A buffered; newer direct PDF B arrives; split text chunk 1 arrives -> chunk 1 must NOT join A."""
    adapter = _adapter(album_delay=0.7)
    adapter._text_batch_split_delay_seconds = 0.35
    release_doc = asyncio.Event()
    file_obj = _make_file_obj(b"pdf-body")

    async def slow_download():
        await release_doc.wait()
        return bytearray(b"pdf-body")

    file_obj.download_as_bytearray = AsyncMock(side_effect=slow_download)
    doc_msg = _make_message(document=_make_document("brief.pdf", "application/pdf", 8, file_obj))
    doc_msg.from_user.id = 1
    doc_msg.message_id = 20
    doc_msg.reply_to_message = None
    doc_msg.quote = None

    async def _fake_cache(_data, *, filename, mime_type, **_kw):
        return SimpleNamespace(path=str(tmp_path / filename), media_type=mime_type, kind="document")

    chunk1 = "q" * 4050
    with (
        patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/a.jpg")),
        patch("gateway.platforms.base.cache_media_bytes_async", new=AsyncMock(side_effect=_fake_cache)),
    ):
        await adapter._handle_media_message(_update(_photo_msg("a", media_group_id="alb-old", message_id=10)), MagicMock())
        doc_task = asyncio.create_task(adapter._handle_media_message(_update(doc_msg), MagicMock()))
        await asyncio.sleep(0.02)  # health: allow HX013 -- let newer document register in-flight before split chunk 1
        await adapter._handle_text_message(_update(_text_msg(chunk1, message_id=21)), MagicMock())
        release_doc.set()
        await doc_task
        await async_wait_until(lambda: adapter.handle_message.await_count >= 3, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    album_ev = next(e for e in events if e.media_urls == ["/tmp/a.jpg"])
    text_ev = next(e for e in events if not e.media_urls)
    assert album_ev.text == ""
    assert text_ev.text == chunk1


@pytest.mark.asyncio
async def test_out_of_order_direct_downloads_respect_min_media_rank(tmp_path):
    """Older direct doc A and newer direct doc B both downloading; B finishes first & stamps min rank on split chunk 1;
    chunk 2 completes text, then A finishes -> A must NOT absorb the text that belonged after B."""
    adapter = _adapter(burst_delay=0.6)
    adapter._text_batch_split_delay_seconds = 0.5
    adapter._text_batch_delay_seconds = 0.4
    release_a, release_b = asyncio.Event(), asyncio.Event()

    def _slow_doc(filename: str, release: asyncio.Event, msg_id: int):
        fobj = _make_file_obj(filename.encode())

        async def _dl():
            await release.wait()
            return bytearray(filename.encode())

        fobj.download_as_bytearray = AsyncMock(side_effect=_dl)
        msg = _make_message(document=_make_document(filename, "application/pdf", len(filename), fobj))
        msg.from_user.id = 1
        msg.message_id = msg_id
        msg.reply_to_message = None
        msg.quote = None
        return msg

    async def _fake_cache(_data, *, filename, mime_type, **_kw):
        return SimpleNamespace(path=str(tmp_path / filename), media_type=mime_type, kind="document")

    chunk1 = "m" * 4050
    with patch("gateway.platforms.base.cache_media_bytes_async", new=AsyncMock(side_effect=_fake_cache)):
        task_a = asyncio.create_task(adapter._handle_media_message(_update(_slow_doc("older.pdf", release_a, 10)), MagicMock()))
        await asyncio.sleep(0.02)  # health: allow HX013 -- ensure A registers before B
        task_b = asyncio.create_task(adapter._handle_media_message(_update(_slow_doc("newer.pdf", release_b, 20)), MagicMock()))
        await asyncio.sleep(0.02)  # health: allow HX013 -- ensure B registers before split text arrives
        await adapter._handle_text_message(_update(_text_msg(chunk1, message_id=21)), MagicMock())
        release_b.set()
        await task_b  # B finishes first, skips incomplete split chunk 1, stamps _MIN_MEDIA_RANK_ATTR = rank(B)+1
        await adapter._handle_text_message(_update(_text_msg("tail", message_id=22)), MagicMock())
        release_a.set()
        await task_a  # A finishes after chunk 2 lowered _last_chunk_len -> min rank MUST still block A!
        await async_wait_until(lambda: adapter.handle_message.await_count >= 3, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    older_ev = next(e for e in events if any(u.endswith("older.pdf") for u in e.media_urls))
    text_ev = next(e for e in events if not e.media_urls)
    assert older_ev.text == ""
    assert chunk1 in text_ev.text and text_ev.text.endswith("tail")


@pytest.mark.asyncio
async def test_reset_generation_eviction_preserves_active_session_isolation(tmp_path, monkeypatch):
    """Evicting stale reset generations past the cap must NOT evict a session with active buffered/in-flight media."""
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    monkeypatch.setattr(pairing, "_MAX_RESET_GENERATION_KEYS", 2)
    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.5
    bind("10")
    try:
        with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/live.jpg")):
            # Reset topic 10, then buffer a fresh photo in topic 10 (carries nonzero reset generation).
            await adapter._handle_media_message(_update(_photo_msg("live", message_id=10)), MagicMock())
            live_ev = next(iter(adapter._pending_photo_batches.values()))
            topic10_key = adapter._event_session_key(live_ev)
            adapter._discard_text_debounce(topic10_key)
            await adapter._handle_media_message(_update(_photo_msg("live", message_id=11)), MagicMock())
            # Trigger resets on 4 unrelated sessions to exceed the 2-key cap.
            for other in ("s-other-1", "s-other-2", "s-other-3", "s-other-4"):
                pairing.release_session_inflight_media(adapter, other)
            # Even after unrelated resets evict older epochs (<= oldest active), live photo still pairs cleanly.
            await adapter._handle_text_message(_update(_text_msg("Still pairs", message_id=12)), MagicMock())
            await async_wait_until(lambda: len(routed) >= 1, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert routed == [("Still pairs", "10", ["/tmp/live.jpg"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_first", [False, True], ids=["fresh_first", "stale_first"])
async def test_unbound_pre_reset_download_stays_isolated_across_eviction_and_merge_order(tmp_path, monkeypatch, stale_first):
    """Unbound photo admitted BEFORE topic 10 reset (retained across >cap unrelated resets by watermark eviction)
    must NEVER merge with a fresh post-reset photo in topic 10 in either merge order or steal post-reset text."""
    from gateway.session import SessionSource, build_session_key
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    monkeypatch.setattr(pairing, "_MAX_RESET_GENERATION_KEYS", 2)
    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.5
    release_stale = asyncio.Event()
    stale_photo = _slow_photo(release_stale, user_id=1)
    stale_photo.message_id = 10
    stale_photo.quote = None
    try:
        topic10_source = SessionSource(platform=Platform.TELEGRAM, chat_id="100", user_id="1", chat_type="dm", thread_id="10")
        topic10_key = build_session_key(topic10_source)
        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
        ):
            # 1. Unbound photo enters download BEFORE topic 10 resets or binds (positive epoch, NOT -1).
            stale_task = asyncio.create_task(adapter._handle_media_message(_update(stale_photo), MagicMock()))
            await asyncio.sleep(0.02)  # health: allow HX013 -- let unbound photo register before topic 10 resets
            # 2. Topic 10 resets while stale_photo is still unbound, then 4 unrelated sessions reset past the 2-key cap.
            pairing.release_session_inflight_media(adapter, topic10_key)
            for other in ("s-other-1", "s-other-2", "s-other-3", "s-other-4"):
                pairing.release_session_inflight_media(adapter, other)
            # Watermark protection MUST keep topic10_key because unbound stale_photo predates it!
            assert topic10_key in pairing._reset_generations(adapter)
            # 3. Topic 10 binds later; test BOTH merge orders (fresh first vs stale first).
            bind("10")
            if stale_first:
                release_stale.set()
                await stale_task
                await adapter._handle_media_message(_update(_photo_msg("fresh", message_id=20)), MagicMock())
            else:
                await adapter._handle_media_message(_update(_photo_msg("fresh", message_id=20)), MagicMock())
                release_stale.set()
                await stale_task
            await adapter._handle_text_message(_update(_text_msg("Post-reset only", message_id=21)), MagicMock())
            await async_wait_until(lambda: len(routed) >= 2, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert sorted(routed) == [("", "10", ["/tmp/post.jpg"]), ("Post-reset only", "10", ["/tmp/fresh.jpg"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_first", [False, True], ids=["fresh_first", "stale_first"])
async def test_unbound_photos_straddling_reset_never_merge_before_delayed_binding(tmp_path, stale_first):
    """Two unbound photos admitted on opposite sides of a topic 10 reset (both still unbound when buffered)
    must stay segregated so delayed bind('10') never produces a mixed stale/fresh aggregate in either order."""
    from gateway.session import SessionSource, build_session_key
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.5
    release_old = asyncio.Event()
    old_photo = _slow_photo(release_old, user_id=1)
    old_photo.message_id = 10
    old_photo.quote = None
    try:
        topic10_source = SessionSource(platform=Platform.TELEGRAM, chat_id="100", user_id="1", chat_type="dm", thread_id="10")
        topic10_key = build_session_key(topic10_source)
        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
        ):
            old_task = asyncio.create_task(adapter._handle_media_message(_update(old_photo), MagicMock()))
            await asyncio.sleep(0.02)  # health: allow HX013 -- let pre-reset unbound photo register before reset
            pairing.release_session_inflight_media(adapter, topic10_key)
            # Both photos finish while STILL unbound (topic 10 not bound yet!), in either order.
            if stale_first:
                release_old.set()
                await old_task
                await adapter._handle_media_message(_update(_photo_msg("fresh", message_id=20)), MagicMock())
            else:
                await adapter._handle_media_message(_update(_photo_msg("fresh", message_id=20)), MagicMock())
                release_old.set()
                await old_task
            # Now topic 10 binds and post-reset text arrives -> ONLY fresh pairs with text, old stays separate!
            bind("10")
            await adapter._handle_text_message(_update(_text_msg("Fresh only", message_id=21)), MagicMock())
            await async_wait_until(lambda: len(routed) >= 2, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert sorted(routed) == [("", "10", ["/tmp/post.jpg"]), ("Fresh only", "10", ["/tmp/fresh.jpg"])]


@pytest.mark.asyncio
async def test_media_timeout_does_not_force_steal_incomplete_split_text(monkeypatch):
    """When CLAIM_MAX_WAIT_SECONDS expires while split text is still waiting for chunk 2, deliver separately."""
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    monkeypatch.setattr(pairing, "CLAIM_MAX_WAIT_SECONDS", 0.15)
    adapter = _adapter(burst_delay=0.1)
    adapter._text_batch_split_delay_seconds = 0.5
    chunk1 = "z" * 4050
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_text_message(_update(_text_msg(chunk1)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=3)
        # Photo flushed alone on timeout without truncating chunk1; chunk2 still joins chunk1 cleanly!
        await adapter._handle_text_message(_update(_text_msg("final-tail", message_id=12)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert events[0].media_urls == ["/tmp/p1.jpg"] and events[0].text == ""
    assert events[1].media_urls == [] and chunk1 in events[1].text and events[1].text.endswith("final-tail")


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["burst_then_text", "interleaved"])
async def test_photo_burst_and_interleaved_text_merge_into_one_turn(order):
    adapter = _adapter(burst_delay=0.5)
    with patch(
        "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
        new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
    ):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        if order == "interleaved":
            await adapter._handle_text_message(_update(_text_msg("Compare both")), MagicMock())
            await asyncio.sleep(0.25)  # health: allow HX013 -- let 0.18 s text fold before p2 lands inside 0.5 s burst
            await adapter._handle_media_message(_update(_photo_msg("p2", message_id=12)), MagicMock())
        else:
            await adapter._handle_media_message(_update(_photo_msg("p2", message_id=12)), MagicMock())
            await adapter._handle_text_message(_update(_text_msg("Compare both")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/p1.jpg", "/tmp/p2.jpg"]
    assert events[0].text == "Compare both"
    assert _media_clause(events[0]) is None


@pytest.mark.asyncio
async def test_image_document_then_short_text_is_one_turn():
    adapter = _adapter(burst_delay=0.5)
    doc = _make_document("shot.png", "image/png", 1024, _make_file_obj(b"png-bytes"))
    msg = _make_message(document=doc)
    msg.from_user.id = 1
    msg.reply_to_message = None
    msg.quote = None
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/shot.png")):
        await adapter._handle_media_message(_update(msg), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("Explain this screenshot")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].message_type == MessageType.PHOTO
    assert events[0].media_urls == ["/tmp/shot.png"]
    assert events[0].text == "Explain this screenshot"


@pytest.mark.asyncio
async def test_photo_then_text_upgrades_reply_context_and_reply_expected():
    """Forum topic root (reply_to_text=None) + reply_expected=False upgrades cleanly from follow-up text."""
    adapter = _adapter(burst_delay=0.5)
    photo_msg = _photo_msg("p1", thread_id=313250)
    text_msg = _text_msg("Look at this quote", thread_id=313250)
    text_msg.reply_to_message = SimpleNamespace(
        message_id=99, text="Quoted message", caption=None,
        from_user=SimpleNamespace(id=2, first_name="Bob", username="bob", is_bot=False),
        photo=None, document=None, voice=None, audio=None, video=None, video_note=None, sticker=None,
    )
    orig_build = adapter._build_message_event

    def _build_with_flags(msg, mtype, **kw):
        ev = orig_build(msg, mtype, **kw)
        if mtype == MessageType.PHOTO:
            ev.reply_to_message_id = "313250"
            ev.reply_to_text = None
            ev.reply_expected = False
        else:
            ev.reply_expected = True
        return ev

    adapter._build_message_event = _build_with_flags
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(photo_msg), MagicMock())
        await adapter._handle_text_message(_update(text_msg), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].reply_to_message_id == "99"
    assert events[0].reply_to_text == "Quoted message"
    assert events[0].reply_expected is True


@pytest.mark.asyncio
async def test_conflicting_reply_quotes_stay_separate_turns():
    adapter = _adapter(burst_delay=0.5)
    photo_msg = _photo_msg("p1")
    text_msg = _text_msg("Reply to another message")
    photo_msg.reply_to_message = SimpleNamespace(
        message_id=50, text="Quote A", caption=None,
        from_user=SimpleNamespace(id=2, first_name="Bob", username="bob", is_bot=False),
        photo=None, document=None, voice=None, audio=None, video=None, video_note=None, sticker=None,
    )
    text_msg.reply_to_message = SimpleNamespace(
        message_id=60, text="Quote B", caption=None,
        from_user=SimpleNamespace(id=3, first_name="Eve", username="eve", is_bot=False),
        photo=None, document=None, voice=None, audio=None, video=None, video_note=None, sticker=None,
    )
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(photo_msg), MagicMock())
        await adapter._handle_text_message(_update(text_msg), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 2
    assert {(e.reply_to_text, tuple(e.media_urls)) for e in events} == {
        ("Quote A", ("/tmp/p1.jpg",)),
        ("Quote B", ()),
    }


@pytest.mark.asyncio
async def test_text_after_photo_already_flushed_is_second_turn():
    adapter = _adapter(burst_delay=0.1)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count == 1, timeout=3)
        await adapter._handle_text_message(_update(_text_msg("Next question")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count == 2, timeout=3)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [("", ["/tmp/p1.jpg"]), ("Next question", [])]


# --- B. Album-then-text (media_group_id) ---


@pytest.mark.asyncio
async def test_photo_album_then_short_text_is_one_turn():
    adapter = _adapter(album_delay=0.5)
    with patch(
        "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
        new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
    ):
        await adapter._handle_media_message(_update(_photo_msg("p1", media_group_id="mg-1")), MagicMock())
        await adapter._handle_media_message(_update(_photo_msg("p2", media_group_id="mg-1", message_id=12)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("Summarize both")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/p1.jpg", "/tmp/p2.jpg"]
    assert events[0].text == "Summarize both"


@pytest.mark.asyncio
async def test_album_with_slow_inflight_sibling_and_followup_text_is_one_turn():
    """Item 1 buffered, item 2 slow in-flight past 0.18 s text delay and 0.3 s album debounce: all 3 merge."""
    adapter = _adapter(album_delay=0.3)
    release = asyncio.Event()
    slow_msg = _slow_photo(release, user_id=1)
    slow_msg.media_group_id = "mg-slow"
    with patch(
        "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
        new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
    ):
        await adapter._handle_media_message(_update(_photo_msg("p1", media_group_id="mg-slow")), MagicMock())
        sibling = asyncio.create_task(adapter._handle_media_message(_update(slow_msg), MagicMock()))
        await adapter._handle_text_message(_update(_text_msg("Both pages")), MagicMock())
        await asyncio.sleep(0.45)  # health: allow HX013 -- proves slow sibling outlasts both text & album debounce
        assert adapter.handle_message.await_count == 0
        release.set()
        await sibling
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/p1.jpg", "/tmp/post.jpg"]
    assert events[0].text == "Both pages"


@pytest.mark.asyncio
async def test_document_album_inlined_text_and_oversized_note_then_text(tmp_path):
    """CAPTION_TEXT_ATTR and ITEM_NOTES_ATTR survive follow-up text and later /goal sibling."""
    adapter = _adapter(album_delay=0.45)
    notes_doc = _make_document("notes.txt", "text/plain", 11, _make_file_obj(b"hello notes"))
    huge_doc = _make_document("huge.zip", "application/zip", adapter._max_doc_bytes + 1, _make_file_obj(b"x"))
    plan_doc = _make_document("plan.txt", "text/plain", 9, _make_file_obj(b"plan body"))

    m1 = _make_message(document=notes_doc, media_group_id="mg-doc")
    m2 = _make_message(document=huge_doc, media_group_id="mg-doc")
    m3 = _make_message(document=plan_doc, caption="/goal summarize", media_group_id="mg-doc")
    for idx, m in enumerate((m1, m2, m3), start=1):
        m.from_user.id = 1
        m.message_id = idx
        m.reply_to_message = None
        m.quote = None

    async def _fake_cache(_data, *, filename, mime_type, **_kw):
        return SimpleNamespace(path=str(tmp_path / filename), media_type=mime_type, kind="document")

    with patch("gateway.platforms.base.cache_media_bytes_async", new=AsyncMock(side_effect=_fake_cache)):
        await adapter._handle_media_message(_update(m1), MagicMock())
        await adapter._handle_media_message(_update(m2), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("focus on Q3")), MagicMock())
        await asyncio.sleep(0.25)  # health: allow HX013 -- let follow-up text fold before /goal sibling arrives
        await adapter._handle_media_message(_update(m3), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].get_command() == "goal"
    assert "focus on Q3" in events[0].get_command_args()
    assert "too large" in events[0].text
    assert _media_clause(events[0]) is None


# --- C. Multi-chunk, split, late & in-flight text after photo ---


@pytest.mark.asyncio
async def test_photo_then_two_rapid_text_chunks_is_one_turn():
    adapter = _adapter(burst_delay=0.5)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("First part")), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("Second part", message_id=12)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/p1.jpg"]
    assert events[0].text == "First part\nSecond part"


@pytest.mark.asyncio
async def test_photo_then_long_split_text_waits_for_second_chunk():
    """Photo (0.25 s) waits for >4096-char split chunk 1 (0.55 s) and its continuation chunk 2."""
    adapter = _adapter(burst_delay=0.25)
    adapter._text_batch_split_delay_seconds = 0.55
    adapter._text_batch_delay_seconds = 0.25
    chunk1 = "a" * 4050
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_text_message(_update(_text_msg(chunk1)), MagicMock())
        await asyncio.sleep(0.35)  # health: allow HX013 -- proves photo waits past its 0.25 s burst for split chunk 2
        assert adapter.handle_message.await_count == 0
        await adapter._handle_text_message(_update(_text_msg("tail-end", message_id=12)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/p1.jpg"]
    assert chunk1 in events[0].text and events[0].text.endswith("tail-end")


@pytest.mark.asyncio
async def test_photo_then_late_text_near_burst_expiry_is_one_turn():
    """Text arriving 50 ms before a 0.35 s photo burst expires (due after photo) still merges."""
    adapter = _adapter(burst_delay=0.35)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await asyncio.sleep(0.30)  # health: allow HX013 -- puts text flush (0.48 s) strictly after photo flush (0.35 s)
        await adapter._handle_text_message(_update(_text_msg("Late question")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/p1.jpg"]
    assert events[0].text == "Late question"


@pytest.mark.asyncio
async def test_inflight_slow_photo_then_concurrent_text_is_one_turn():
    """Photo still downloading past 0.18 s when follow-up text arrives: text waits and merges caption-first."""
    adapter = _adapter(burst_delay=0.2)
    release = asyncio.Event()
    photo_msg = _slow_photo(release, user_id=1)
    photo_msg.caption = "Receipt"
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/post.jpg")):
        photo_task = asyncio.create_task(adapter._handle_media_message(_update(photo_msg), MagicMock()))
        await asyncio.sleep(0.02)  # health: allow HX013 -- let photo handler enter download before text arrives
        await adapter._handle_text_message(_update(_text_msg("How much?")), MagicMock())
        await asyncio.sleep(0.35)  # health: allow HX013 -- outlasts 0.18 s text delay while photo is in flight
        assert adapter.handle_message.await_count == 0
        release.set()
        await photo_task
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/post.jpg"]
    assert events[0].text == "Receipt\n\nHow much?"


# --- D. Commands, clarify, edit, and mute boundaries ---


@pytest.mark.asyncio
@pytest.mark.parametrize("album", [False, True], ids=["single", "album"])
@pytest.mark.parametrize("cmd", ["/new", "/reset", "/stop"])
async def test_photo_or_album_then_reset_command_drops_buffered_media(tmp_path, album, cmd):
    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.8
    bind("10")
    try:
        with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
            await adapter._handle_media_message(
                _update(_photo_msg("p1", media_group_id="mg-reset" if album else None)), MagicMock())
            assert adapter._pending_photo_batches or adapter._media_group_events
            adapter._discard_text_debounce(adapter._event_session_key(
                next(iter((adapter._pending_photo_batches or adapter._media_group_events).values()))
            ))
            await adapter._handle_command(_update(_text_msg(cmd)), MagicMock())
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert routed == [(cmd, "10", [])]


@pytest.mark.asyncio
async def test_photo_then_status_command_does_not_merge_or_drop_photo():
    adapter = _adapter(burst_delay=0.4)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_command(_update(_text_msg("/status")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [("/status", []), ("", ["/tmp/p1.jpg"])]


@pytest.mark.asyncio
async def test_photo_then_near_limit_split_command_stays_separate():
    adapter = _adapter(burst_delay=0.35)
    adapter._text_batch_split_delay_seconds = 0.45
    long_cmd = "/queue " + ("x" * 4090)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_command(_update(_text_msg(long_cmd)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("tail", message_id=12)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 2
    photo_ev = next(e for e in events if e.media_urls)
    cmd_ev = next(e for e in events if not e.media_urls)
    assert photo_ev.text == ""
    assert cmd_ev.text.startswith("/queue ") and cmd_ev.text.endswith("tail")


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["restart gateway", "/c1a", " /model"])
async def test_photo_then_command_text_via_text_handler_stays_separate(text):
    adapter = _adapter(burst_delay=0.45)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_text_message(_update(_text_msg(text)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [(text, []), ("", ["/tmp/p1.jpg"])]


@pytest.mark.asyncio
async def test_photo_then_text_skipped_while_clarify_prompt_is_pending():
    adapter = _adapter(burst_delay=0.45)
    with (
        patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")),
        patch("approval.clarify_gateway.get_pending_for_session", return_value=object()),
    ):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("2")), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [("2", []), ("", ["/tmp/p1.jpg"])]


@pytest.mark.asyncio
async def test_photo_then_edited_message_does_not_merge():
    from datetime import UTC, datetime

    adapter = _adapter(burst_delay=0.45)
    edited_msg = _text_msg("Edited older message")
    edited_msg.edit_date = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
    edited_update = SimpleNamespace(
        update_id=2, message=None, edited_message=edited_msg, effective_message=edited_msg,
        channel_post=None, edited_channel_post=None, business_message=None, edited_business_message=None,
    )
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_text_message(edited_update, MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [("Edited older message", []), ("", ["/tmp/p1.jpg"])]


@pytest.mark.asyncio
async def test_photo_before_mute_does_not_absorb_muted_text():
    from gateway.chat_mute import clear_chat_mute, set_chat_mute

    adapter = _adapter(burst_delay=0.45)
    mute_key = "telegram:100"
    try:
        with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
            await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
            set_chat_mute(mute_key, at=time.time() - 0.001)
            # Mark photo as pre-mute and text as post-mute explicitly
            for ev in adapter._pending_photo_batches.values():
                ev._received_at = time.time() - 10.0
            await adapter._handle_text_message(_update(_text_msg("Muted message")), MagicMock())
            await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        clear_chat_mute(mute_key)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [("Muted message", []), ("", ["/tmp/p1.jpg"])]


# --- E. Isolation: cross-sender, observed groups, cross-topic & topic recovery ---


@pytest.mark.asyncio
async def test_different_sender_in_group_does_not_merge():
    adapter = _adapter(burst_delay=0.5)
    adapter._is_user_authorized_from_message = lambda _msg: True
    adapter._is_group_chat = lambda _msg: True
    adapter._gate_or_observe = lambda *_a, **_kw: True
    adapter._should_process_message = lambda *_a, **_kw: True
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1", user_id=1)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("Hello from user 2", user_id=2)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.media_urls) for e in events] == [("Hello from user 2", []), ("", ["/tmp/p1.jpg"])]


@pytest.mark.asyncio
async def test_observed_group_same_sender_merges_cleanly_and_other_sender_stays_separate():
    adapter = _adapter(burst_delay=0.5)
    adapter._is_user_authorized_from_message = lambda _msg: True
    adapter._is_group_chat = lambda _msg: True
    adapter._gate_or_observe = lambda *_a, **_kw: True
    adapter._should_process_message = lambda *_a, **_kw: True
    adapter._telegram_observe_unmentioned_group_messages = lambda: True
    adapter._telegram_observe_allowed_chats = lambda: {"100"}
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1", user_id=1)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("Unrelated", user_id=2)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("Explain this", user_id=1, message_id=13)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 2
    photo_ev = next(e for e in events if e.media_urls)
    other_ev = next(e for e in events if not e.media_urls)
    assert "Explain this" in photo_ev.text
    assert photo_ev.text.count("|1]") == 1  # no duplicate [User1|1] attribution header
    assert "Unrelated" in other_ev.text and other_ev.media_urls == []


@pytest.mark.asyncio
async def test_different_explicit_topics_do_not_merge():
    adapter = _adapter(burst_delay=0.6)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1", thread_id=10)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("In topic 20", thread_id=20)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 2, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert [(e.text, e.source.thread_id, e.media_urls) for e in events] == [
        ("In topic 20", "20", []),
        ("", "10", ["/tmp/p1.jpg"]),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("album", [False, True], ids=["single", "album"])
async def test_topic_mode_photo_then_text_keeps_topic_when_newer_topic_binds_during_debounce(tmp_path, album):
    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.5
    adapter.config.extra["media_group_wait_seconds"] = 0.5
    bind("10")
    try:
        with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
            await adapter._handle_media_message(
                _update(_photo_msg("p1", media_group_id="mg-10" if album else None)), MagicMock())
            await adapter._handle_text_message(_update(_text_msg("Check this")), MagicMock())
            bind("20")  # binds while buffered: must NOT pull the topic-10 turn into topic 20
            await async_wait_until(lambda: len(routed) >= 1, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert routed == [("Check this", "10", ["/tmp/p1.jpg"])]


@pytest.mark.asyncio
async def test_topic_mode_two_photo_then_text_pairs_with_rebind_stay_isolated(tmp_path):
    """Photo1->q1 in topic 10, bind(20), Photo2->q2 in topic 20 inside one burst window stay separate."""
    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.7
    bind("10")
    try:
        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=lambda data, **_kw: f"/cache/{data.decode()}.jpg"),
        ):
            await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
            await adapter._handle_text_message(_update(_text_msg("q1")), MagicMock())
            bind("20")
            await adapter._handle_media_message(_update(_photo_msg("p2", message_id=12)), MagicMock())
            await adapter._handle_text_message(_update(_text_msg("q2", message_id=13)), MagicMock())
            await async_wait_until(lambda: len(routed) >= 2, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert sorted(routed) == [("q1", "10", ["/cache/p1.jpg"]), ("q2", "20", ["/cache/p2.jpg"])]


@pytest.mark.asyncio
async def test_topic_mode_unbound_photo_then_first_bind_then_text_is_one_turn(tmp_path):
    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.6
    try:
        with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/cache/p1.jpg")):
            await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
            bind("10")
            await adapter._handle_text_message(_update(_text_msg("First topic")), MagicMock())
            await async_wait_until(lambda: len(routed) >= 1, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert routed == [("First topic", "10", ["/cache/p1.jpg"])]


@pytest.mark.asyncio
async def test_unbound_media_sync_fallback_materializes_routing_before_merge(tmp_path):
    """If wait_pending_text_for_media takes the missing-task fallback on an unbound photo, it materializes
    topic 10 onto the photo so a later bind(20) cannot re-route the merged turn."""
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 60.0
    try:
        with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/cache/p1.jpg")):
            await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
            bind("10")
            await adapter._handle_text_message(_update(_text_msg("Fallback topic 10")), MagicMock())
            # Simulate a missing/completed text task so wait_pending_text_for_media hits the sync fallback.
            for t in list(adapter._pending_text_batch_tasks.values()):
                t.cancel()
            adapter._pending_text_batch_tasks.clear()
            media_key = next(iter(adapter._pending_photo_batches))
            await pairing.wait_pending_text_for_media(
                adapter, adapter._pending_photo_batches, {media_key: asyncio.current_task()}, media_key)
            bind("20")
            media_ev = adapter._pending_photo_batches.pop(media_key)
            for t in list(adapter._pending_photo_batch_tasks.values()):
                t.cancel()
            adapter._pending_photo_batch_tasks.clear()
            await adapter.handle_message(media_ev)
    finally:
        db.close()
    assert routed == [("Fallback topic 10", "10", ["/cache/p1.jpg"])]


@pytest.mark.asyncio
async def test_unbound_photo_after_prior_topic_reset_still_pairs_after_rebind(tmp_path):
    """Topic 10 was reset BEFORE an unbound photo arrived; when the photo later resolves into topic 10,
    its admission epoch is AFTER the reset so follow-up text MUST still pair with it."""
    from gateway.session import SessionSource, build_session_key
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.5
    try:
        topic10_source = SessionSource(platform=Platform.TELEGRAM, chat_id="100", user_id="1", chat_type="dm", thread_id="10")
        pairing.release_session_inflight_media(adapter, build_session_key(topic10_source))
        with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/cache/p1.jpg")):
            # Photo arrives AFTER topic 10's reset (while unbound).
            await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
            bind("10")
            await adapter._handle_text_message(_update(_text_msg("Pairs into reset topic")), MagicMock())
            await async_wait_until(lambda: len(routed) >= 1, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert routed == [("Pairs into reset topic", "10", ["/cache/p1.jpg"])]


@pytest.mark.asyncio
async def test_winning_media_timeout_prevents_older_buffered_album_from_stealing_text(monkeypatch):
    """Older album A (long delay) + newer burst B (short delay) + split text T: when B times out waiting for T,
    B raises T's min media rank so older album A does NOT steal T after B dispatches."""
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    monkeypatch.setattr(pairing, "CLAIM_MAX_WAIT_SECONDS", 0.12)
    adapter = _adapter(burst_delay=0.1, album_delay=0.8)
    adapter._text_batch_split_delay_seconds = 0.45
    chunk1 = "k" * 4050
    with patch(
        "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
        new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
    ):
        await adapter._handle_media_message(_update(_photo_msg("old", media_group_id="alb-old", message_id=10)), MagicMock())
        await adapter._handle_media_message(_update(_photo_msg("new", message_id=20)), MagicMock())
        await adapter._handle_text_message(_update(_text_msg(chunk1, message_id=21)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 3, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert {tuple(e.media_urls): e.text for e in events} == {
        ("/tmp/new.jpg",): "",
        (): chunk1,
        ("/tmp/old.jpg",): "",
    }


@pytest.mark.asyncio
async def test_topic_split_album_lane_pairs_text_into_matching_topic(tmp_path):
    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter.config.extra["media_group_wait_seconds"] = 0.6
    bind("10")
    try:
        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=lambda data, **_kw: f"/cache/{data.decode()}.jpg"),
        ):
            await adapter._handle_media_message(_update(_photo_msg("p1", media_group_id="mg-split")), MagicMock())
            bind("20")
            await adapter._handle_media_message(_update(_photo_msg("p2", media_group_id="mg-split", message_id=12)), MagicMock())
            await adapter._handle_text_message(_update(_text_msg("Only for twenty")), MagicMock())
            await async_wait_until(lambda: len(routed) >= 2, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert sorted(routed) == [("", "10", ["/cache/p1.jpg"]), ("Only for twenty", "20", ["/cache/p2.jpg"])]


# --- F. Teardown, settlement & bidirectional sandwich ---


@pytest.mark.asyncio
async def test_settle_delayed_inbound_succeeds_without_cancelled_error():
    """Idle restart settlement must not hit RuntimeError when text folds into buffered photo."""
    adapter = _adapter(burst_delay=0.35)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("Settle cleanly")), MagicMock())
        assert adapter.holds_unadmitted_input() is True
        await adapter._settle_delayed_inbound()
    assert adapter.holds_unadmitted_input() is False
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/p1.jpg"]
    assert events[0].text == "Settle cleanly"


@pytest.mark.asyncio
async def test_teardown_and_reconnect_replays_folded_photo_and_text_once():
    adapter = _adapter(burst_delay=60.0)
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/p1.jpg")):
        await adapter._handle_media_message(_update(_photo_msg("p1")), MagicMock())
        await adapter._handle_text_message(_update(_text_msg("Keep across disconnect")), MagicMock())
        await async_wait_until(lambda: not adapter._pending_text_batches, timeout=3)
        adapter._mark_disconnected()
        await adapter._cancel_pending_delivery_tasks()
        assert len(adapter._held_inbound_events) == 1
        assert adapter._held_inbound_events[0].media_urls == ["/tmp/p1.jpg"]
        assert adapter._held_inbound_events[0].text == "Keep across disconnect"
        adapter._mark_connected()
        await adapter._held_inbound_redispatch_task
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/p1.jpg"]
    assert events[0].text == "Keep across disconnect"


@pytest.mark.asyncio
async def test_sandwich_text_then_photo_then_followup_text_is_one_turn():
    """Text1 -> slow photo -> Text2 all land in one turn in chronological order."""
    adapter = _adapter(burst_delay=0.45)
    release = asyncio.Event()
    with patch("plugins.platforms.telegram.adapter.cache_image_from_bytes_async", new=AsyncMock(return_value="/tmp/post.jpg")):
        await adapter._handle_text_message(_update(_text_msg("Intro question")), MagicMock())
        photo = asyncio.create_task(adapter._handle_media_message(_update(_slow_photo(release, user_id=1)), MagicMock()))
        await asyncio.sleep(0.3)  # health: allow HX013 -- download outlasts 0.18 s text delay
        release.set()
        await photo
        await adapter._handle_text_message(_update(_text_msg("Also check bottom right", message_id=12)), MagicMock())
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/post.jpg"]
    assert events[0].text == "Intro question\n\nAlso check bottom right"


# --- Cross-session reset isolation regression tests ---


@pytest.mark.asyncio
@pytest.mark.parametrize("album", [False, True], ids=["burst", "album"])
async def test_reset_in_other_bound_topic_does_not_split_photo_burst_or_album(tmp_path, album):
    """Topic-mode repro: topics 10 and 20 bound; photo A in topic 20 -> reset topic 10 -> photo B in topic 20
    must stay one turn with both images (never split by topic 10's reset)."""
    from gateway.session import SessionSource, build_session_key

    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.35
    adapter.config.extra["media_group_wait_seconds"] = 0.35
    try:
        bind("10")
        bind("20")
        topic10_key = build_session_key(
            SessionSource(platform=Platform.TELEGRAM, chat_id="100", user_id="1", chat_type="dm", thread_id="10")
        )
        mgid = "alb-topic20" if album else None
        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
        ):
            await adapter._handle_media_message(
                _update(_photo_msg("a", thread_id=20, media_group_id=mgid, message_id=10)), MagicMock()
            )
            adapter._discard_text_debounce(topic10_key)
            await adapter._handle_media_message(
                _update(_photo_msg("b", thread_id=20, media_group_id=mgid, message_id=11)), MagicMock()
            )
            await async_wait_until(lambda: len(routed) >= 1, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert routed == [("", "20", ["/tmp/a.jpg", "/tmp/b.jpg"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("album", [False, True], ids=["burst", "album"])
async def test_bare_adapter_unrelated_session_reset_does_not_split_photo_burst_or_album(album):
    """Bare-adapter repro (no topic recovery hook): resetting an unrelated session must not split an active burst/album."""
    adapter = _adapter(burst_delay=0.35, album_delay=0.35)
    mgid = "alb-bare" if album else None
    with patch(
        "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
        new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
    ):
        await adapter._handle_media_message(
            _update(_photo_msg("a", media_group_id=mgid, message_id=10)), MagicMock()
        )
        adapter._discard_text_debounce("agent:main:telegram:dm:999")
        await adapter._handle_media_message(
            _update(_photo_msg("b", media_group_id=mgid, message_id=11)), MagicMock()
        )
        await async_wait_until(lambda: adapter.handle_message.await_count >= 1, timeout=5)
        await _wait_buffers_empty(adapter)
    events = [c.args[0] for c in adapter.handle_message.await_args_list]
    assert len(events) == 1
    assert events[0].media_urls == ["/tmp/a.jpg", "/tmp/b.jpg"]


@pytest.mark.asyncio
@pytest.mark.parametrize("album", [False, True], ids=["burst", "album"])
async def test_non_topic_dm_with_recovery_hook_not_split_by_other_dm_or_group_reset(tmp_path, album):
    """In production, `_topic_recovery_fn` is always installed on TelegramAdapter. A non-topic DM (chat 200)
    must NOT have its photo burst/album split when another DM (chat 100) or a group resets."""
    from gateway.session import SessionSource, build_session_key

    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.35
    adapter.config.extra["media_group_wait_seconds"] = 0.35
    try:
        bind("10")
        other_dm_key = build_session_key(
            SessionSource(platform=Platform.TELEGRAM, chat_id="100", user_id="1", chat_type="dm", thread_id="10")
        )
        group_key = build_session_key(
            SessionSource(platform=Platform.TELEGRAM, chat_id="-500", user_id="1", chat_type="group")
        )
        mgid = "alb-dm200" if album else None
        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
        ):
            await adapter._handle_media_message(
                _update(_photo_msg("a", chat_id=200, user_id=2, media_group_id=mgid, message_id=10)), MagicMock()
            )
            adapter._discard_text_debounce(other_dm_key)
            adapter._discard_text_debounce(group_key)
            await adapter._handle_media_message(
                _update(_photo_msg("b", chat_id=200, user_id=2, media_group_id=mgid, message_id=11)), MagicMock()
            )
            await async_wait_until(lambda: len(routed) >= 1, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert routed == [("", None, ["/tmp/a.jpg", "/tmp/b.jpg"])]


@pytest.mark.asyncio
async def test_group_chat_burst_not_split_by_unrelated_reset(tmp_path):
    """Group messages with topic recovery installed are never unbound lobby items and stay one burst across resets."""
    from gateway.session import SessionSource, build_session_key

    adapter, db, _bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.35
    try:
        other_key = build_session_key(
            SessionSource(platform=Platform.TELEGRAM, chat_id="100", user_id="1", chat_type="dm", thread_id="10")
        )
        msg_a = _photo_msg("a", chat_id=-500, user_id=1, message_id=10)
        msg_a.chat.type = "supergroup"
        msg_b = _photo_msg("b", chat_id=-500, user_id=1, message_id=11)
        msg_b.chat.type = "supergroup"
        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
        ):
            await adapter._handle_media_message(_update(msg_a), MagicMock())
            adapter._discard_text_debounce(other_key)
            await adapter._handle_media_message(_update(msg_b), MagicMock())
            await async_wait_until(lambda: len(routed) >= 1, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert routed == [("", None, ["/tmp/a.jpg", "/tmp/b.jpg"])]


@pytest.mark.asyncio
async def test_unbound_general_topic_1_photos_straddling_reset_never_merge_before_delayed_binding(tmp_path):
    """General-topic (thread_id=1) lobby photos straddling a same-DM topic reset stay segregated before bind('10')."""
    from gateway.session import SessionSource, build_session_key
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    adapter, db, bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.45
    release_old = asyncio.Event()
    old_photo = _slow_photo(release_old, user_id=1)
    old_photo.message_id = 10
    old_photo.message_thread_id = 1
    old_photo.quote = None
    try:
        topic10_key = build_session_key(
            SessionSource(platform=Platform.TELEGRAM, chat_id="100", user_id="1", chat_type="dm", thread_id="10")
        )
        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
        ):
            old_task = asyncio.create_task(adapter._handle_media_message(_update(old_photo), MagicMock()))
            await asyncio.sleep(0.02)  # health: allow HX013 -- let pre-reset General lobby photo register
            pairing.release_session_inflight_media(adapter, topic10_key)
            release_old.set()
            await old_task
            await adapter._handle_media_message(
                _update(_photo_msg("fresh", thread_id=1, message_id=20)), MagicMock()
            )
            bind("10")
            await adapter._handle_text_message(
                _update(_text_msg("Fresh General", thread_id=1, message_id=21)), MagicMock()
            )
            await async_wait_until(lambda: len(routed) >= 2, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
    assert sorted(routed) == [("", "10", ["/tmp/post.jpg"]), ("Fresh General", "10", ["/tmp/fresh.jpg"])]


@pytest.mark.asyncio
async def test_dm_barrier_weakref_reclaimed_and_monotone_after_gc(tmp_path):
    """WeakValueDictionary DM lobby barriers reclaim when events finish and recreate with a strictly higher epoch."""
    import gc
    from plugins.platforms.telegram import telegram_text_photo_pairing as pairing

    adapter, db, _bind, routed = _topic_mode_rig(tmp_path)
    adapter._media_batch_delay_seconds = 0.05
    try:
        with patch(
            "plugins.platforms.telegram.adapter.cache_image_from_bytes_async",
            new=AsyncMock(side_effect=lambda data, **_kw: f"/tmp/{data.decode()}.jpg"),
        ):
            await adapter._handle_media_message(_update(_photo_msg("first", message_id=10)), MagicMock())
            barriers = pairing._dm_barriers(adapter)
            assert len(barriers) == 1
            first_epoch = next(iter(barriers.values())).epoch
            await async_wait_until(lambda: len(routed) >= 1, timeout=5)
            await _wait_buffers_empty(adapter)
            routed.clear()
            gc.collect()
            assert len(barriers) == 0

            await adapter._handle_media_message(_update(_photo_msg("second", message_id=11)), MagicMock())
            assert len(barriers) == 1
            second_epoch = next(iter(barriers.values())).epoch
            assert second_epoch > first_epoch
            await async_wait_until(lambda: len(routed) >= 1, timeout=5)
            await _wait_buffers_empty(adapter)
    finally:
        db.close()
