"""
Tests for #24870 — Telegram: audio file attachments must NOT be routed to STT.

Telegram distinguishes three kinds of audio payloads:
  - message.voice  → Opus/OGG voice message  → STT pipeline
  - message.audio  → audio file attachment   → file path note, NOT STT
  - message.document (audio mime) → generic file route

These tests confirm that:
  1. MessageType.VOICE events still flow through the STT pipeline.
  2. MessageType.AUDIO events bypass STT and get a file-path context note instead.
  3. Mixed media lists (voice + audio) split correctly.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
import hermes_yaml as yaml

from gateway.config import GatewayConfig, Platform, load_gateway_config
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


def _make_runner(stt_enabled: bool = True) -> GatewayRunner:
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=stt_enabled)
    runner.adapters = {}
    runner._model = "test-model"
    runner._base_url = ""
    runner._has_setup_skill = lambda: False
    return runner


def _voice_event(path: str = "/tmp/voice.ogg") -> MessageEvent:
    return MessageEvent(
        text="",
        message_type=MessageType.VOICE,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm"),
        media_urls=[path],
        media_types=["audio/ogg"],
    )


def _audio_event(path: str = "/tmp/song.mp3") -> MessageEvent:
    return MessageEvent(
        text="",
        message_type=MessageType.AUDIO,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm"),
        media_urls=[path],
        media_types=["audio/mpeg"],
    )


# ---------------------------------------------------------------------------
# 1. VOICE still goes through STT
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_voice_message_still_transcribed():
    """MessageType.VOICE must still be sent through _enrich_message_with_transcription."""
    runner = _make_runner(stt_enabled=True)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm")
    event = _voice_event("/tmp/voice.ogg")

    with patch(
        "speech.transcription.transcriber.transcribe_audio",
        return_value={"success": True, "transcript": "hello world", "provider": "whisper"},
    ) as mock_transcribe:
        result = await runner._prepare_inbound_message_text(
            event=event,
            source=source,
            history=[],
        )

    mock_transcribe.assert_called_once_with("/tmp/voice.ogg", None, "gateway")
    # The transcript passes through as a plain quoted line — no "voice message"
    # meta-commentary in the LLM-visible prompt.
    assert "hello world" in result


# ---------------------------------------------------------------------------
# 2. AUDIO file attachment bypasses STT
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_audio_attachment_context_note_format(monkeypatch):
    """Context note for audio file attachments should include the file path and guidance."""
    monkeypatch.setenv('TERMINAL_ENV', 'local')
    runner = _make_runner(stt_enabled=True)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm")
    event = _audio_event("/tmp/cache_12345_my_song.mp3")

    with patch(
        "speech.transcription.transcriber.transcribe_audio",
        side_effect=AssertionError("must not be called"),
    ):
        result = await runner._prepare_inbound_message_text(event=event, source=source, history=[])

    # STT must not run (transcribe_audio raises); the agent sees the file path.
    assert result and "/tmp/cache_12345_my_song.mp3" in result


@pytest.mark.asyncio
async def test_opted_in_audio_file_is_transcribed_and_keeps_its_path(tmp_path, monkeypatch):
    """``stt.transcribe_audio_files: true`` sends an audio file to STT; the path note stays (#24870)."""
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump({"stt": {"transcribe_audio_files": True}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    runner = _make_runner()
    runner.config = load_gateway_config()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm")
    event = _audio_event("/tmp/cache_12345_forwarded_note.m4a")

    with patch(
        "speech.transcription.transcriber.transcribe_audio",
        return_value={"success": True, "transcript": "see you at noon", "provider": "whisper"},
    ) as mock_transcribe:
        result = await runner._prepare_inbound_message_text(event=event, source=source, history=[])

    mock_transcribe.assert_called_once_with("/tmp/cache_12345_forwarded_note.m4a", None, "gateway")
    assert "see you at noon" in result
    assert "forwarded_note.m4a" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("primary_opt_in", [True, False])
async def test_audio_file_opt_in_follows_the_receiving_profile(primary_opt_in, monkeypatch):
    """Receiving-profile policy controls actual inbound STT; unloaded profiles fail closed."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    runner = _make_runner()
    runner.config = GatewayConfig.from_dict({"stt": {"transcribe_audio_files": primary_opt_in}})
    runner._primary_profile_name = "default"
    runner._profile_configs = {
        "family": GatewayConfig.from_dict({"stt": {"transcribe_audio_files": not primary_opt_in}})
    }
    for profile, expected in [(None, primary_opt_in), ("family", not primary_opt_in), ("unloaded", False)]:
        event = _audio_event()
        event.source.profile = profile
        with patch(
            "speech.transcription.transcriber.transcribe_audio",
            return_value={"success": True, "transcript": "see you at noon", "provider": "whisper"},
        ) as transcribe:
            result = await runner._prepare_inbound_message_text(event=event, source=event.source, history=[])
        assert transcribe.call_count == int(expected)
        assert ("see you at noon" in result) is expected
        assert event.media_urls[0] in result


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["ordinary", "busy-steer"])
async def test_every_opted_in_audio_file_reaches_the_agent_whatever_stt_returns(busy, tmp_path, monkeypatch):
    """Heard, failed, wordless and repeated recordings each keep their path; a busy steer never eats them."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    clips = {name: tmp_path / f"{name}.mp3" for name in ("heard", "failed", "silent", "repeat")}
    for name, clip in clips.items():
        clip.write_bytes(b"heard" if name == "repeat" else name.encode())
    runner = _make_runner()
    runner.config = GatewayConfig.from_dict({"stt": {"transcribe_audio_files": True}})
    runner._delivery_adapter_for = lambda _source: None
    event = _audio_event()
    event.text, event.media_urls, event.media_types = "listen", [str(c) for c in clips.values()], ["audio/mpeg"] * 4
    results = {"heard": {"success": True, "transcript": "ship it on friday"}, "silent": {"success": True, "transcript": ""}}

    def stt(path, *_args, **_kwargs):
        return results.get(Path(path).stem, {"success": False, "transcript": ""})

    with patch("speech.transcription.transcriber.transcribe_audio", side_effect=stt), \
         patch("speech.transcription.transcriber.transcribe_audio_local_fallback",
               return_value={"success": False, "transcript": ""}):
        if busy:  # the steer attempt that comes before the message gets its own turn
            await runner._prepare_busy_steer_text(event)
            assert not runner._pending_event_audio_paths(event), "a steered file would never reach its own turn"
        text = await runner._prepare_inbound_message_text(event=event, source=event.source, history=[])
    assert text.count("ship it on friday") == 1
    assert [name for name, clip in clips.items() if str(clip) not in text] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("choices, caption, answer", [
    (None, "both attached", "[cancelled]"), (None, "", "[cancelled]"), (["staging", "prod"], "2", "prod"),
])
async def test_audio_file_sent_to_an_open_question_arrives_whole(choices, caption, answer, monkeypatch):
    """A text answer would drop the PDF next to the recording: the message takes over the turn instead."""
    from approval import clarify_gateway
    runner = _make_runner()
    runner.config = GatewayConfig.from_dict({"stt": {"transcribe_audio_files": True}})
    runner._delivery_adapter_for = lambda _source: None
    runner._current_session_run_generation = lambda _key: 7
    event = _audio_event()
    event.message_type, event.text = MessageType.DOCUMENT, caption
    event.media_urls, event.media_types = ["/tmp/a.pdf", "/tmp/a.mp3"], ["application/pdf", "audio/mpeg"]
    entry = clarify_gateway.register("cl-audio", "sess-audio", "When?", choices)
    try:
        reply = await runner._hm_clarify_reply(event, event.source, "sess-audio")
        withdrawn = answer == "[cancelled]"
        assert entry.response == (clarify_gateway.CANCELLED if withdrawn else answer)
        assert (reply, runner._clarify_takeover(event, "sess-audio")) == ((None, True) if withdrawn else ("", False))
    finally:
        clarify_gateway.clear_session("sess-audio")


# ---------------------------------------------------------------------------
# 3. STT disabled still results in no transcription for audio file attachments
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4. Telegram gateway: msg.audio → MessageType.AUDIO (not VOICE)
# ---------------------------------------------------------------------------

