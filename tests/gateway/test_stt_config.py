"""Gateway STT config tests — honor stt.enabled: false from config.yaml."""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import hermes_yaml as yaml

from gateway.config import GatewayConfig, Platform, load_gateway_config
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource


def test_load_gateway_config_bridges_stt_enabled_from_config_yaml(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump({"stt": {"enabled": False}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    config = load_gateway_config()

    assert config.stt_enabled is False


@pytest.mark.asyncio
async def test_enrich_message_with_transcription_returns_tuple_for_empty_content_placeholder():
    """A successful transcription whose caption is the empty-content placeholder
    must still return the ``(text, transcripts)`` tuple.

    The Discord adapter delivers a captionless voice note as the literal
    ``"(The user sent a message with no text content)"`` placeholder. When STT
    succeeds we strip that redundant placeholder and return just the transcript
    prefix — but the method's contract (and every caller, which unpacks the
    result as ``text, transcripts = ...``) requires a 2-tuple. Returning a bare
    string here raised ``ValueError: too many values to unpack`` and dropped the
    whole voice message on the floor.
    """
    from gateway.run import GatewayRunner

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=True)
    runner._has_setup_skill = lambda: False

    with patch(
        "speech.transcription.transcriber.transcribe_audio",
        return_value={
            "success": True,
            "transcript": "hello from a captionless voice note",
            "provider": "local_command",
        },
    ):
        result, transcripts = await runner._enrich_message_with_transcription(
            "(The user sent a message with no text content)",
            ["/tmp/voice.ogg"],
        )

    # The redundant placeholder is stripped, leaving only the transcript prefix.
    assert "hello from a captionless voice note" in result
    assert "(The user sent a message with no text content)" not in result
    # Crucially, the transcripts are still surfaced so callers can echo them.
    assert transcripts == ["hello from a captionless voice note"]


@pytest.mark.asyncio
async def test_transcript_precedes_the_media_marker():
    """Order matters: the transcript is the message, the marker is metadata.

    #41603 moved to a bare quoted transcript so the model replies to the words
    instead of narrating that a voice message arrived. Putting the marker first
    would reintroduce exactly that — the model leads with the attachment rather
    than the content — so the transcript stays on the first line.
    """
    from gateway.run import GatewayRunner

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=True)
    runner._has_setup_skill = lambda: False

    with patch(
        "speech.transcription.transcriber.transcribe_audio",
        return_value={"success": True, "transcript": "send fifty", "provider": "local"},
    ):
        result, _ = await runner._enrich_message_with_transcription(
            "",
            ["/tmp/cache/audio/aud_abc123.ogg"],
        )

    assert result.index('"send fifty"') < result.index("[User sent audio:")


@pytest.mark.asyncio
async def test_empty_transcript_still_emits_no_media_marker():
    """The empty/inaudible sentinel (#41603) is unchanged by this fix.

    That branch deliberately does NOT surface a transcript, and it `continue`s
    before the append — so it must not start emitting a media marker either, or
    a silent clip would look to a consumer like a normal voice note.
    """
    from gateway.run import GatewayRunner

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=True)
    runner._has_setup_skill = lambda: False

    with patch(
        "speech.transcription.transcriber.transcribe_audio",
        return_value={"success": True, "transcript": "   ", "provider": "local"},
    ):
        result, transcripts = await runner._enrich_message_with_transcription(
            "caption",
            ["/tmp/cache/audio/aud_abc123.ogg"],
        )

    assert "empty or inaudible" in result
    assert '""' not in result
    assert "[User sent audio:" not in result
    assert transcripts == []


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    {"success": True, "transcript": " ", "provider": "openai"},
    {"success": False, "transcript": "", "error": "returned empty transcript", "no_speech": True},
], ids=["empty-text", "no-speech"])
@pytest.mark.parametrize("heard", ["call me back at six", ""], ids=["speech", "silent"])
async def test_no_words_from_the_configured_engine_asks_the_installed_local_one(answer, heard, tmp_path, monkeypatch):
    """An answer without words is checked with an installed TinyASR (#158158). When that hears nothing either, the
    note says so and names the recording."""
    from gateway.run_inbound_transcription import transcribe_one_clip
    from speech.transcription import tinyasr, transcriber

    clip = tmp_path / "note.ogg"
    clip.write_bytes(b"OggS" + bytes(600))
    monkeypatch.setattr(transcriber, "_load_stt_config", lambda: {"provider": "openai"})
    monkeypatch.setattr(transcriber, "transcribe_audio", lambda *_a: dict(answer))
    monkeypatch.setattr(tinyasr, "engine_path", lambda: tmp_path / "hermes-asr")

    def local(_path, _config, *, download=True):
        assert not download  # never fetches a model for a second opinion
        return {"success": True, "transcript": heard, "provider": "local", "model": "tinyasr"}

    monkeypatch.setattr(tinyasr, "transcribe", local)
    monkeypatch.setattr(transcriber, "transcribe_audio_local_fallback",
                        lambda _path: {"success": True, "transcript": "Thank you for watching"})  # Whisper on silence
    transcript, note = await transcribe_one_clip(str(clip))
    assert transcript == (heard or None)
    assert clip.name in note
    assert ("empty or inaudible" in note) == (not heard)


@pytest.mark.asyncio
async def test_each_clip_in_a_batch_keeps_its_own_path():
    """Several voice notes in one turn must each stay individually locatable.

    A shared or last-wins marker would silently collapse a multi-clip turn to
    one recoverable attachment, which is the same data loss one layer in.
    """
    from gateway.run import GatewayRunner

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=True)
    runner._has_setup_skill = lambda: False

    transcripts_by_path = {
        "/tmp/cache/audio/aud_one.ogg": "first clip",
        "/tmp/cache/audio/aud_two.ogg": "second clip",
    }

    def fake_transcribe(path, *args, **kwargs):
        return {
            "success": True,
            "transcript": transcripts_by_path[path],
            "provider": "local",
        }

    with patch("speech.transcription.transcriber.transcribe_audio", side_effect=fake_transcribe):
        result, transcripts = await runner._enrich_message_with_transcription(
            "",
            list(transcripts_by_path),
        )

    assert "[User sent audio: /tmp/cache/audio/aud_one.ogg]" in result
    assert "[User sent audio: /tmp/cache/audio/aud_two.ogg]" in result
    assert transcripts == ["first clip", "second clip"]
