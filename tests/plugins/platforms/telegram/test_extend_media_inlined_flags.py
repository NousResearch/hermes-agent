"""Regression tests for preserving media_text_inlined across extend_media and Telegram producers."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway.platforms.base import CachedMedia
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session_envelope import _media_clause
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_voice_mention import cache_inbound_voice


def test_extend_media_preserves_media_text_inlined_flags():
    first = MessageEvent(
        text="",
        media_urls=["/tmp/a.pdf"],
        media_types=["application/pdf"],
        media_text_inlined=[False],
        media_filenames=["a.pdf"],
    )
    second = MessageEvent(
        text="",
        media_urls=["/tmp/b.pdf"],
        media_types=["application/pdf"],
        media_text_inlined=[False],
        media_filenames=["b.pdf"],
    )

    first.extend_media(second)

    assert _media_clause(first) is None
    assert first.media_urls == ["/tmp/a.pdf", "/tmp/b.pdf"]
    assert first.media_types == ["application/pdf", "application/pdf"]
    assert first.media_filenames == ["a.pdf", "b.pdf"]
    assert first.media_text_inlined == [False, False]


@pytest.mark.parametrize(
    ("left_urls", "left_flags", "right_urls", "right_flags", "expected_flags"),
    [
        (["/tmp/a.jpg"], [], ["/tmp/b.pdf"], [False], [None, False]),
        (["/tmp/a.txt"], [True], ["/tmp/b.jpg"], [], [True, None]),
        (["/tmp/a.jpg"], [], ["/tmp/b.jpg"], [], [None, None]),
        ([], [], ["/tmp/b.pdf"], [False], [False]),
        (["/tmp/a.pdf"], [False], [], [], [False]),
    ],
)
def test_extend_media_aligns_mixed_and_legacy_inline_flags(
    left_urls, left_flags, right_urls, right_flags, expected_flags
):
    left = MessageEvent(
        text="",
        media_urls=list(left_urls),
        media_types=["application/octet-stream"] * len(left_urls),
        media_text_inlined=list(left_flags),
    )
    right = MessageEvent(
        text="",
        media_urls=list(right_urls),
        media_types=["application/octet-stream"] * len(right_urls),
        media_text_inlined=list(right_flags),
    )

    left.extend_media(right)

    assert _media_clause(left) is None
    assert left.media_text_inlined == expected_flags


def test_set_cached_media_sets_single_false_flag_and_clears_stale():
    event = MessageEvent(
        text="",
        media_urls=["/tmp/old1.jpg", "/tmp/old2.jpg"],
        media_types=["image/jpeg", "image/jpeg"],
        media_text_inlined=[True, False],
    )

    TelegramAdapter._set_cached_media(
        event, "/tmp/photo.jpg", "image/jpeg", MessageType.PHOTO, "[Telegram] Cached %s"
    )

    assert _media_clause(event) is None
    assert event.media_urls == ["/tmp/photo.jpg"]
    assert event.media_types == ["image/jpeg"]
    assert event.media_text_inlined == [False]


@pytest.mark.asyncio
async def test_cache_inbound_av_and_voice_set_false_flags(tmp_path):
    adapter = object.__new__(TelegramAdapter)
    adapter.config = SimpleNamespace(extra={})
    adapter._telegram_media_size_allowed = lambda source, label: (True, None)
    adapter._surface_media_cache_failure = AsyncMock()

    av_event = MessageEvent(
        text="",
        media_urls=["/tmp/old1.mp3", "/tmp/old2.mp3"],
        media_types=["audio/mp3", "audio/mp3"],
        media_text_inlined=[True, False],
    )
    cached_audio = str(tmp_path / "cached.mp3")
    with (
        patch(
            "plugins.platforms.telegram.adapter.fetch_telegram_file",
            new=AsyncMock(return_value=(SimpleNamespace(file_path="voice.mp3"), b"ID3")),
        ),
        patch(
            "plugins.platforms.telegram.adapter.cache_audio_from_bytes_async",
            new=AsyncMock(return_value=cached_audio),
        ),
    ):
        await adapter._cache_inbound_av(
            SimpleNamespace(), av_event, SimpleNamespace(file_size=3), "audio file", "audio", ".mp3", "audio/mp3"
        )

    assert _media_clause(av_event) is None
    assert av_event.media_urls == [cached_audio]
    assert av_event.media_text_inlined == [False]

    voice_event = MessageEvent(
        text="",
        media_urls=["/tmp/old.ogg", "/tmp/old2.ogg"],
        media_types=["audio/ogg", "audio/ogg"],
        media_text_inlined=[True, True],
    )
    await cache_inbound_voice(adapter, SimpleNamespace(), voice_event, ["/tmp/clip1.ogg", "/tmp/clip2.ogg"])

    assert _media_clause(voice_event) is None
    assert voice_event.media_urls == ["/tmp/clip1.ogg", "/tmp/clip2.ogg"]
    assert voice_event.media_text_inlined == [False, False]


@pytest.mark.asyncio
async def test_pdf_caching_image_burst_and_mixed_text_pdf_merge(tmp_path):
    adapter = object.__new__(TelegramAdapter)
    adapter.config = SimpleNamespace(extra={})
    adapter._max_doc_bytes = 20 * 1024 * 1024
    adapter._merge_caption = TelegramAdapter._merge_caption
    adapter._telegram_media_size_allowed = lambda source, label: (True, None)
    adapter._surface_media_cache_failure = AsyncMock()

    pdf1_path = str(tmp_path / "statement-1.pdf")
    pdf2_path = str(tmp_path / "statement-2.pdf")
    note_path = str(tmp_path / "readme.txt")
    photo_path = str(tmp_path / "receipt.jpg")

    cached_items = [
        CachedMedia(pdf1_path, "application/pdf", "document", "statement-1.pdf"),
        CachedMedia(pdf2_path, "application/pdf", "document", "statement-2.pdf"),
        CachedMedia(note_path, "text/plain", "document", "readme.txt"),
    ]
    fetched_payloads = [
        (SimpleNamespace(file_path="statement-1.pdf"), b"%PDF-1.4\n1 0 obj\n"),
        (SimpleNamespace(file_path="statement-2.pdf"), b"%PDF-1.4\n2 0 obj\n"),
        (SimpleNamespace(file_path="readme.txt"), b"summary line\n"),
    ]

    with (
        patch("plugins.platforms.telegram.adapter.fetch_telegram_file", new=AsyncMock(side_effect=fetched_payloads)),
        patch("gateway.platforms.base.cache_media_bytes_async", new=AsyncMock(side_effect=cached_items)),
    ):
        ev_pdf1 = MessageEvent(text="", message_type=MessageType.DOCUMENT)
        await adapter._cache_inbound_document(
            SimpleNamespace(
                document=SimpleNamespace(file_name="statement-1.pdf", mime_type="application/pdf", file_size=20),
                caption=None,
            ),
            ev_pdf1,
        )
        ev_pdf2 = MessageEvent(text="", message_type=MessageType.DOCUMENT)
        await adapter._cache_inbound_document(
            SimpleNamespace(
                document=SimpleNamespace(file_name="statement-2.pdf", mime_type="application/pdf", file_size=20),
                caption=None,
            ),
            ev_pdf2,
        )
        ev_note = MessageEvent(text="", message_type=MessageType.DOCUMENT)
        await adapter._cache_inbound_document(
            SimpleNamespace(
                document=SimpleNamespace(file_name="readme.txt", mime_type="text/plain", file_size=13),
                caption=None,
            ),
            ev_note,
        )

    ev_photo = MessageEvent(text="", message_type=MessageType.PHOTO)
    TelegramAdapter._set_cached_media(
        ev_photo, photo_path, "image/jpeg", MessageType.PHOTO, "[Telegram] Cached %s"
    )

    merged = ev_pdf1
    for part in (ev_pdf2, ev_photo, ev_note):
        merged.extend_media(part)

    assert _media_clause(merged) is None
    assert merged.media_urls == [pdf1_path, pdf2_path, photo_path, note_path]
    assert merged.media_text_inlined == [False, False, False, True]


def test_native_admission_still_rejects_malformed_media_text_inlined():
    mismatch = MessageEvent(
        text="",
        media_urls=["/tmp/a.pdf", "/tmp/b.pdf"],
        media_types=["application/pdf", "application/pdf"],
        media_text_inlined=[False],
    )
    assert _media_clause(mismatch) == "media_text_inlined_length"

    bad_type = MessageEvent(
        text="",
        media_urls=["/tmp/a.pdf"],
        media_types=["application/pdf"],
        media_text_inlined=["invalid"],  # type: ignore[list-item]
    )
    assert _media_clause(bad_type) == "media_text_inlined"
