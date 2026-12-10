"""Runner auto-TTS is the fallback: a reply that already carries its own audio (the agent's
MEDIA-tag / [[audio_as_voice]] file) must not ALSO get the runner's synthesized voice — both
used to go out, so the chat heard two voices (the double-audio report of item 204).

The guard in ``_should_send_voice_reply`` mirrors the base adapter's ``not media_files`` check
(``_wants_auto_tts``, gateway/platforms/base.py); the MEDIA scan runs through the delivery
path's own ``extract_media``, so example tags in code blocks never count as audio. The TTS
provider is strictly mocked: no model load, no provider call, no network."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource

_AUDIO_EXTS = [".ogg", ".wav", ".mp3", ".opus", ".m4a", ".flac"]


def _make_runner() -> GatewayRunner:
    with patch("gateway.run.GatewayRunner._load_voice_modes", return_value={}):
        runner = GatewayRunner.__new__(GatewayRunner)
        runner._voice_mode = {}
        runner.adapters = {}
    return runner


def _make_adapter(platform: Platform = Platform.TELEGRAM) -> MagicMock:
    adapter = MagicMock()
    adapter.platform = platform
    adapter._auto_tts_mode = "all"
    adapter._should_auto_tts_for_chat = MagicMock(return_value=True)
    adapter._streaming_tts_turn_completed = MagicMock(return_value=False)
    adapter.send_voice = AsyncMock()
    return adapter


def _make_event(platform: Platform = Platform.TELEGRAM, chat_id: str = "123",
                message_type: MessageType = MessageType.TEXT) -> MessageEvent:
    return MessageEvent(
        text="trigger",
        source=SessionSource(platform=platform, chat_id=chat_id, user_id="u1", user_name="User"),
        message_type=message_type,
        message_id="456",
    )


def _voice_on(runner: GatewayRunner, event: MessageEvent) -> None:
    runner._voice_mode[runner._voice_key_for_source(event.source)] = "all"


def _setup(platform: Platform = Platform.TELEGRAM, message_type: MessageType = MessageType.TEXT):
    runner = _make_runner()
    adapter = _make_adapter(platform)
    runner.adapters[platform] = adapter
    event = _make_event(platform, message_type=message_type)
    _voice_on(runner, event)
    return runner, adapter, event


# =====================================================================
# (a) Response with own audio -> runner TTS skipped, no TTS call
# =====================================================================

def test_response_with_own_audio_media_tag_skips_runner_tts(tmp_path):
    runner, _adapter, event = _setup()
    audio = tmp_path / "note.ogg"
    audio.write_bytes(b"fake ogg opus")
    response = f" hier die Sprachnotiz\n\nMEDIA:{audio} [[audio_as_voice]]"

    assert runner._should_send_voice_reply(event, response, []) is False


def test_skip_logs_one_info_line_with_reason_and_ids(caplog):
    """The skip must be verifiable in the gateway log: exactly one INFO line naming the
    session (chat) and the turn (trigger message) plus the reason."""
    runner, _adapter, event = _setup()
    response = "hier\n\n[[audio_as_voice]]\nMEDIA:/tmp/note.ogg"

    with caplog.at_level("INFO", logger="gateway.run"):
        assert runner._should_send_voice_reply(event, response, []) is False
    skip_lines = [r for r in caplog.records
                  if r.levelname == "INFO" and "runner TTS skipped" in r.getMessage()]
    assert len(skip_lines) == 1
    message = skip_lines[0].getMessage()
    assert "response contains own audio" in message
    assert "h:" in message  # hash_for_log chat + message id, never the raw identifiers
    assert "123" not in message and "456" not in message


@pytest.mark.asyncio
async def test_deliver_turn_response_makes_no_tts_call_for_own_audio_reply(tmp_path):
    """The real caller seam (``_hmwa_deliver_turn_response``): an own-audio reply returns the
    text for the adapter WITHOUT consulting the TTS tool at all."""
    runner, adapter, event = _setup()
    audio = tmp_path / "note.ogg"
    audio.write_bytes(b"fake ogg opus")
    response = f" hier\n\nMEDIA:{audio} [[audio_as_voice]]"

    class _Entry:
        session_id = "s1"

    with patch("tools.tts_tool.text_to_speech_tool") as tts:
        result = await runner._hmwa_deliver_turn_response(
            event, event.source, _Entry(), "agent:main:telegram:dm:123", None, {}, [],
            response, None, False)

    assert result == response
    tts.assert_not_called()
    adapter.send_voice.assert_not_awaited()


# =====================================================================
# (b) Response without audio -> TTS call as before
# =====================================================================

@pytest.mark.asyncio
async def test_deliver_turn_response_synthesizes_for_audio_less_reply(tmp_path):
    runner, adapter, event = _setup()
    requested = []

    def fake_tts(*, text, output_path):
        requested.append(output_path)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(b"fake mp3")
        return json.dumps({"success": True, "file_path": output_path, "provider": "gemini"})

    class _Entry:
        session_id = "s1"

    with patch("tools.tts_tool.text_to_speech_tool", side_effect=fake_tts):
        result = await runner._hmwa_deliver_turn_response(
            event, event.source, _Entry(), "agent:main:telegram:dm:123", None, {}, [],
            "hello there", None, False)

    assert result == "hello there"
    assert len(requested) == 1  # the runner synthesized exactly one file, as before
    adapter.send_voice.assert_awaited_once()


def test_response_without_audio_still_returns_true():
    runner, _adapter, event = _setup()

    assert runner._should_send_voice_reply(event, "plain text reply", []) is True


# =====================================================================
# (c) Marker / extension variants
# =====================================================================

@pytest.mark.parametrize("ext", _AUDIO_EXTS)
def test_every_audio_extension_counts_as_own_audio(tmp_path, ext):
    runner, _adapter, event = _setup()
    media = tmp_path / f"note{ext}"
    media.write_bytes(b"x")
    response = f"done\n\nMEDIA:{media}"

    assert runner._should_send_voice_reply(event, response, []) is False


def test_voice_marker_alone_counts_as_own_audio():
    runner, _adapter, event = _setup()
    response = "[[audio_as_voice]]\nMEDIA:/tmp/x.ogg"

    assert runner._should_send_voice_reply(event, response, []) is False


def test_marker_counts_even_without_audio_extension():
    """The agent flagged the reply as voice audio: the runner must not add a second voice
    even if the attached file's extension is not one of the known audio ones."""
    runner, _adapter, event = _setup()
    response = "[[audio_as_voice]]\nMEDIA:/tmp/x.bin"

    assert runner._should_send_voice_reply(event, response, []) is False


@pytest.mark.parametrize("ext", [".pdf", ".png", ".txt"])
def test_non_audio_media_tag_does_not_suppress_runner_tts(tmp_path, ext):
    runner, _adapter, event = _setup()
    media = tmp_path / f"file{ext}"
    media.write_bytes(b"x")
    response = f"done\n\nMEDIA:{media}"

    assert runner._should_send_voice_reply(event, response, []) is True


def test_media_tag_inside_code_block_does_not_count_as_own_audio():
    """A MEDIA tag in a code block / quote is an example, never delivered (extract_media
    masks it): the runner stays the fallback and synthesizes."""
    runner, _adapter, event = _setup()
    response = "So geht das:\n\n```\nMEDIA:/tmp/fake.ogg\n```\nFertig."

    assert runner._should_send_voice_reply(event, response, []) is True


def test_guard_applies_to_voice_input_too():
    """Streamed voice-input turns (already_sent) also carry their MEDIA tags verbatim:
    the guard must fire there as well."""
    runner, _adapter, event = _setup(message_type=MessageType.VOICE)
    response = "hier\n\nMEDIA:/tmp/note.ogg [[audio_as_voice]]"

    assert runner._should_send_voice_reply(event, response, [], already_sent=True) is False
