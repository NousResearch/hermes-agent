"""This turn's media notes follow the ``[New message]`` marker, not the channel-history block.

Regression for #172024: ``_prepare_inbound_message_text`` wrapped ``channel_context`` before the
voice and attachment enrichment ran, so each note was prepended above the history block. A
captionless voice message left nothing after ``[New message]``, and the model often answered
that no transcript had arrived.
"""

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.run_inbound_transcription import transcript_note
from gateway.session import SessionSource

_BACKFILL = "[Recent channel messages]\n[Bob] anyone around?"
_SPOKEN = "What is the capital of France?"


def _runner() -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake")},
    )
    runner.adapters = {}
    runner._session_model_overrides = {}

    async def transcribe(path, transcribe_audio, transcribe_audio_local_fallback):  # STT is the only stub
        return _SPOKEN, transcript_note(_SPOKEN, path)

    runner._transcribe_one_clip = transcribe  # type: ignore[method-assign]
    return runner


def _source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1", user_name="Alice",
    )


def _voice_event(tmp_path, text: str) -> MessageEvent:
    clip = tmp_path / "voice.ogg"
    clip.write_bytes(b"OggS-voice")
    return MessageEvent(
        text=text, message_type=MessageType.VOICE, source=_source(),
        media_urls=[str(clip)], media_types=["audio/ogg"], channel_context=_BACKFILL,
    )


@pytest.mark.asyncio
async def test_captionless_voice_transcript_follows_the_new_message_marker(tmp_path):
    event = _voice_event(tmp_path, "")
    result = await _runner()._prepare_inbound_message_text(event=event, source=event.source, history=[])
    assert result == f"{_BACKFILL}\n\n[New message]\n{transcript_note(_SPOKEN, event.media_urls[0])}"


@pytest.mark.asyncio
async def test_captioned_voice_keeps_transcript_and_caption_together(tmp_path):
    event = _voice_event(tmp_path, "please answer this")
    result = await _runner()._prepare_inbound_message_text(event=event, source=event.source, history=[])
    note = transcript_note(_SPOKEN, event.media_urls[0])
    assert result == f"{_BACKFILL}\n\n[New message]\n{note}\n\nplease answer this"


@pytest.mark.asyncio
async def test_document_note_follows_the_new_message_marker(tmp_path):
    doc = tmp_path / "report.pdf"
    doc.write_bytes(b"%PDF-1.4")
    event = MessageEvent(
        text="", message_type=MessageType.DOCUMENT, source=_source(),
        media_urls=[str(doc)], media_types=["application/pdf"], channel_context=_BACKFILL,
    )
    result = await _runner()._prepare_inbound_message_text(event=event, source=event.source, history=[])
    assert result is not None
    head, marker, turn = result.partition("\n\n[New message]\n")
    assert (head, marker) == (_BACKFILL, "\n\n[New message]\n")
    assert "report.pdf" in turn and "report.pdf" not in head
