"""ElevenLabs stops serving its Default voices (Hermes' default among them) after 2026-12-31: once it
refuses one, speech goes on in the replacement voice."""

import pytest

from speech.synthesis import elevenlabs_voices
from speech.synthesis.providers import DEFAULT_ELEVENLABS_VOICE_ID, _generate_elevenlabs
from speech.synthesis.streaming import ElevenLabsStreamer
from speech.voice.client_config import resolve_client_voice_config
from tools import tts_tool

STAND_IN = elevenlabs_voices.EXPIRED_VOICE_STAND_INS[DEFAULT_ELEVENLABS_VOICE_ID]
GONE = (404, {"detail": {"type": "not_found", "code": "voice_not_found", "message": "The voice was not found."}})
NO_CREDITS = (402, {"detail": {"type": "payment_required", "code": "insufficient_credits",
                               "message": "Not enough credits for this voice."}})


class _ApiError(Exception):
    """The SDK's ``elevenlabs.core.api_error.ApiError`` shape (status_code + parsed JSON body)."""

    def __init__(self, status_code, body):
        super().__init__(f"status_code: {status_code}, body: {body}")
        self.status_code, self.body = status_code, body


@pytest.fixture
def vendor(monkeypatch):
    """``(refusals by voice id, voices asked for, tts config)``; a voice without a refusal speaks."""
    refusals, asked = {}, []

    class _TTS:
        def convert(self, *, voice_id, **_kw):  # a generator: the SDK fails on the first chunk
            asked.append(voice_id)
            if voice_id in refusals:
                raise _ApiError(*refusals[voice_id])
            yield b"audio"

    class _Client:
        text_to_speech = _TTS()

    config = {"provider": "elevenlabs", "elevenlabs": {}}
    monkeypatch.setattr(tts_tool, "_import_elevenlabs", lambda: lambda **_kw: _Client())
    monkeypatch.setattr(tts_tool, "_resolve_provider_key", lambda *_a: "key-a")
    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: config)
    monkeypatch.setattr(elevenlabs_voices, "_refused", set())
    return refusals, asked, config


def test_a_retired_default_voice_is_replaced_on_every_speech_path(vendor, tmp_path):
    refusals, asked, config = vendor
    refusals[DEFAULT_ELEVENLABS_VOICE_ID] = GONE

    out = tmp_path / "reply.mp3"
    _generate_elevenlabs("Hello.", str(out), config)
    assert out.read_bytes() == b"audio"
    assert list(ElevenLabsStreamer(config, config["elevenlabs"]).stream("Again.")) == [b"audio"]

    assert asked == [DEFAULT_ELEVENLABS_VOICE_ID, STAND_IN, STAND_IN]
    direct = resolve_client_voice_config()["tts"]  # the Desktop asks ElevenLabs itself, and retries itself
    assert (direct["voice"], direct["voice_stand_in"]) == (DEFAULT_ELEVENLABS_VOICE_ID, STAND_IN)


def test_other_voices_and_other_refusals_are_not_replaced(vendor, tmp_path):
    refusals, asked, config = vendor
    refusals.update({DEFAULT_ELEVENLABS_VOICE_ID: NO_CREDITS, "myOwnClonedVoice0001": GONE})
    out = str(tmp_path / "reply.mp3")

    with pytest.raises(RuntimeError, match="Not enough credits"):
        _generate_elevenlabs("Hello.", out, config)
    config["elevenlabs"]["voice_id"] = "myOwnClonedVoice0001"
    with pytest.raises(RuntimeError, match="was not found"):
        _generate_elevenlabs("Hello.", out, config)
    assert resolve_client_voice_config()["tts"]["voice_stand_in"] is None

    config["elevenlabs"]["voice_id"] = "CwhRBWXzGAHq8TQ4Fs17"  # a Default voice while it is still served
    _generate_elevenlabs("Hello.", out, config)
    assert asked == [DEFAULT_ELEVENLABS_VOICE_ID, "myOwnClonedVoice0001", "CwhRBWXzGAHq8TQ4Fs17"]
