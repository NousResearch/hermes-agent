"""Regression tests for #176618: sanitize gateway attachment notes in ``/undo`` previews."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.context_references import format_reference_value
from agent.i18n import t
from agent.media_input import VIDEO_GROUP_LABEL_PREFIX
from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import CachedMedia
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner, _build_document_context_note, _build_media_placeholder
from gateway.run_inbound import GatewayInboundMixin
from gateway.run_inbound_media import audio_marker, durable_user_text, unprepared_user_text
from gateway.session import SessionSource, SessionStore, label_shared_sender
from gateway.session_busy_controls import steer_media_text
from hermes_cli.cli_chat_turn_mixin import _media_path_notes
from plugins.platforms.telegram.telegram_group_observe import observed_media_note
from tests.fixtures.storage_seed import seed_messages, seed_session

_ACCOUNT = "alice_secret_user"
_POSIX = f"/Users/{_ACCOUNT}/.hermes"
_TRICKY = f"/Users/{_ACCOUNT}/Bob's Files [v2]/.hermes"
_WIN = rf"C:\Users\{_ACCOUNT}\Bob's Files [v2]\.hermes"
_SHA = "a" * 64
_GROUP = SessionSource(platform=Platform.TELEGRAM, chat_id="-100123", chat_type="group", user_id="u1", user_name="Bob")


def _placeholder(mtype: MessageType, mime: str, path: str) -> str:
    return _build_media_placeholder(MessageEvent(text="", message_type=mtype, source=_GROUP, media_urls=[path], media_types=[mime]))


_DOC_BIN = _build_document_context_note("Q1 [draft].pdf", f"{_TRICKY}/cache/documents/d.pdf", "application/pdf", content_inlined=False)
_DOC_INLINED = _build_document_context_note("n.txt", _WIN + r"\cache\documents\n.txt", "text/plain", content_inlined=True)
_IMG_NOTE = CachedMedia(f"{_TRICKY}/cache/images/i.jpg", "image/jpeg", "image", "bob [1].jpg").context_note()
_REFS = "\n".join([
    "Compare with @file:src/main.py",
    "@image:" + format_reference_value(f"{_TRICKY}/image_cache/shot [1].png"),
    "@file:" + format_reference_value(_WIN + r"\document_cache\d [1].pdf"),
    "@file:" + format_reference_value(f"{_POSIX}/profiles/work/native-inputs/{_SHA}/spec.pdf"),
])

_NOTE_CASES = [
    (audio_marker("Ship it Friday", f"{_POSIX}/cache/audio/v1.ogg"), '"Ship it Friday"'),
    (f"{audio_marker('Ship it', f'{_TRICKY}/cache/audio/v [1].ogg')}\n\nCheck staging", '"Ship it"\n\nCheck staging'),
    (audio_marker(None, f"{_POSIX}/cache/audio/v2.ogg"), "[voice message]"),
    (audio_marker(None, _WIN + r"\cache\audio\v [2].ogg"), "[voice message]"),
    (audio_marker(None, None), "[voice message]"),
    (GatewayInboundMixin._prepend_inbound_media_file_notes("Summarize", [f"{_POSIX}/cache/audio/a.mp3"], []), "Summarize"),
    (GatewayInboundMixin._prepend_inbound_media_file_notes("", [], [_WIN + r"\cache\videos\v [2].mp4"]), "[attachment]"),
    (f"{_DOC_BIN}\n\nExtract", "Extract"),
    (_build_document_context_note("big.log", _WIN + r"\cache\documents\b.log", "text/plain", content_inlined=False), "[attachment]"),
    (f"{_DOC_INLINED}\n\n[Content of n.txt]:\nhi", "[Content of n.txt]:\nhi"),
    (_build_document_context_note("r.pdf", None, "application/pdf", content_inlined=False), "[attachment]"),
    (_placeholder(MessageType.PHOTO, "image/jpeg", f"{_POSIX}/cache/images/i.jpg"), "[attachment]"),
    (_placeholder(MessageType.VOICE, "audio/ogg", f"{_POSIX}/cache/audio/v.ogg"), "[attachment]"),
    (_placeholder(MessageType.VIDEO, "video/mp4", _WIN + r"\cache\videos\v.mp4"), "[attachment]"),
    (_placeholder(MessageType.DOCUMENT, "application/pdf", f"{_TRICKY}/cache/documents/d [1].pdf"), "[attachment]"),
    (steer_media_text("Focus on chart", [f"{_TRICKY}/cache/images/s [1].png"], ["image/png"]), "Focus on chart"),
    (steer_media_text("", [f"{_POSIX}/cache/images/s.png"], ["image/png"]), "[attachment]"),
    (f"{_IMG_NOTE}\n\nWhat?", "What?"),
    (observed_media_note(CachedMedia(_WIN + r"\cache\documents\s.pdf", "application/pdf", "document", "s.pdf")), "[attachment]"),
    (label_shared_sender(_GROUP, _IMG_NOTE, group_sessions_per_user=False), "[attachment]"),
    (f"[Replied-to audio 'v [1].ogg' saved at: {_POSIX}/cache/audio/v.ogg] [Any transcript quoted above...]\n\nAnswer", "Answer"),
    (
        f"[Image attached at: {_POSIX}/cache/images/i.jpg]\n"
        f"[Audio attached at: {_POSIX}/cache/audio/a.mp3 | 0:42]\n"
        f"[Video attached at: {_WIN}\\cache\\videos\\v.mp4 | 0:15]\n"
        f"[The user sent an image but I couldn't see it with vision_analyze using image_url: {_POSIX}/cache/images/i.jpg]\n"
        f"[If you need a closer look, use vision_analyze with image_url: {_POSIX}/cache/images/i.jpg ~]\n\nSummarize",
        "Summarize",
    ),
    (f"{VIDEO_GROUP_LABEL_PREFIX}{_TRICKY}/cache/videos/v [1].mp4 | 4 frames in order, one every 1s from t=0s to t=3.0s; soundtrack attached as audio]", "[attachment]"),
    (_media_path_notes([f"{_POSIX}/cache/audio/a.mp3"], [_WIN + r"\cache\videos\v [1].mp4"]), "[attachment]"),
    (f"{_media_path_notes([f'{_TRICKY}/cache/audio/a [1].mp3'], [f'{_POSIX}/cache/videos/v.mp4'])}\n\nCompare clips", "Compare clips"),
    (f"[User attached file: {_TRICKY}/cache/documents/spec [1].pdf]\nReview section 2", "Review section 2"),
    (f"[User attached file: {_WIN}\\cache\\documents\\spec.pdf]", "[attachment]"),
    (_REFS, "Compare with @file:src/main.py"),
]


@pytest.mark.parametrize(("stored", "expected"), _NOTE_CASES)
def test_undo_preview_strips_gateway_notes(stored, expected):
    from gateway.run_inbound_media import undo_preview_text
    result = undo_preview_text(stored)
    assert _ACCOUNT not in result
    assert result == expected


@pytest.mark.asyncio
async def test_undo_preview_stt_disabled_and_durable_refs(tmp_path, monkeypatch):
    from gateway.run_inbound_media import undo_preview_text

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=False)
    clip = tmp_path / _ACCOUNT / "cache" / "audio" / "clip [1].ogg"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"OggS")
    monkeypatch.setattr("gateway.run._probe_audio_duration", AsyncMock(return_value="0:18"))
    stt_only, _ = await runner._enrich_message_with_transcription("", [str(clip)])
    stt_cap, _ = await runner._enrich_message_with_transcription("Listen", [str(clip)])
    assert _ACCOUNT in stt_only and _ACCOUNT not in undo_preview_text(stt_only)
    assert undo_preview_text(stt_only) == "[voice message]"
    assert undo_preview_text(stt_cap) == "Listen"

    img = tmp_path / _ACCOUNT / "cache" / "images" / "shot [1].png"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    evt = MessageEvent(text="Check @file:src/main.py", message_type=MessageType.PHOTO, source=_GROUP, media_urls=[str(img)], media_types=["image/png"])
    evt._gateway_vision_note = ("[vision note]\n\n", [str(img)])
    durable = durable_user_text(evt, "[vision note]\n\n" + evt.text)
    unprepared = unprepared_user_text(MessageEvent(text="", message_type=MessageType.DOCUMENT, source=_GROUP, media_urls=[str(img)], media_types=["application/pdf"]))
    assert _ACCOUNT not in undo_preview_text(durable)
    assert undo_preview_text(durable) == "Check @file:src/main.py"
    assert undo_preview_text(unprepared) == "[attachment]"


@pytest.mark.parametrize("plain", [
    "Hello world",
    f"The report is saved at: /Users/{_ACCOUNT}/Desktop/notes.txt",
    "@file:src/main.py",
    f"@file:/Users/{_ACCOUNT}/myrepo/src/main.py",
    "  leading and trailing  \n\n\nwith extra blank lines  ",
    "Quoted [brackets] and 'apostrophes' saved at: desk",
])
def test_undo_preview_plain_text_unchanged(plain):
    from gateway.run_inbound_media import undo_preview_text
    assert undo_preview_text(plain) == plain


def _make_store_runner(tmp_path, monkeypatch, sid: str, stored: str):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config = GatewayConfig()
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=config)
    seed_session(store.persistence, sid, "telegram")
    seed_messages(store.persistence, sid, {"role": "user", "content": stored}, {"role": "assistant", "content": "Done."})
    monkeypatch.setattr(store, "get_or_create_session", lambda _src: SimpleNamespace(session_id=sid, last_prompt_tokens=10))
    runner = object.__new__(GatewayRunner)
    runner.config = config
    runner.session_store = store
    runner._evict_cached_agent = lambda _key: None
    runner._record_model_friction = lambda *args, **kwargs: None
    runner._checkpoint_manager = lambda _source: None
    runner._session_key_for_source = lambda _source: "agent:main:telegram:group:-100123"
    return store, runner


@pytest.mark.asyncio
async def test_undo_command_strips_path_and_truncates_after_stripping(tmp_path, monkeypatch):
    doc_path = f"{_POSIX}/cache/documents/doc_999_long_report.pdf"
    note = _build_document_context_note("long_report.pdf", doc_path, "application/pdf", content_inlined=False)
    caption = "A" * 150 + " " + "B" * 100
    stored = f"{note}\n\n{caption}"
    store, runner = _make_store_runner(tmp_path, monkeypatch, "real-undo-sid", stored)
    try:
        reply = await runner._handle_undo_command(MessageEvent(text="/undo", message_type=MessageType.TEXT, source=_GROUP))
        assert _ACCOUNT not in reply
        assert doc_path not in reply
        assert reply == t("gateway.undo.removed", turns=1, count=2, preview=caption[:200] + "...")
        seed_session(store.persistence, "raw-rewind-sid", "telegram")
        seed_messages(store.persistence, "raw-rewind-sid", {"role": "user", "content": stored}, {"role": "assistant", "content": "Done."})
        assert store.rewind_session("raw-rewind-sid")["target_text"] == stored
    finally:
        store.close_all_db_handles()


@pytest.mark.parametrize(("head", "repeat"), [
    ("[document 'a", "' saved at: "),
    ("[Video frames from x", " | "),
    ("[The user sent an image but ", "vision_analyze "),
])
def test_long_unclosed_note_line_is_not_quadratic(head, repeat):
    """An inlined document can hold a huge line that looks like a note; it must not stall the gateway."""
    from gateway.run_inbound_media import undo_preview_text
    line = head + repeat * (300_000 // len(repeat))
    started = time.perf_counter()
    assert undo_preview_text(line) == line
    assert time.perf_counter() - started < 2


@pytest.mark.asyncio
async def test_retry_command_keeps_attachment_note_intact(tmp_path, monkeypatch):
    doc_path = f"{_POSIX}/cache/documents/doc_999_invoice.pdf"
    stored = f"{_build_document_context_note('invoice.pdf', doc_path, 'application/pdf', content_inlined=False)}\n\nTotal?"
    store, runner = _make_store_runner(tmp_path, monkeypatch, "real-retry-sid", stored)
    try:
        resent: list[str] = []
        runner._handle_message = AsyncMock(side_effect=lambda evt: resent.append(evt.text) or "retried")
        reply = await runner._handle_retry_command(MessageEvent(text="/retry", message_type=MessageType.TEXT, source=_GROUP))
        assert reply == "retried"
        assert resent == [stored]
        assert doc_path in resent[0]
    finally:
        store.close_all_db_handles()
