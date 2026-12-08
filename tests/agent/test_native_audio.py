"""Native audio part translation retains actual audio; malformed blocks cannot degrade to text-only."""

import base64

import pytest

from agent.native_audio import GEMINI_AUDIO_MIMES, gemini_audio_part


@pytest.mark.parametrize("fmt,mime", list(GEMINI_AUDIO_MIMES.items()))
def test_gemini_audio_part_translates_supported_formats(fmt, mime):
    encoded = base64.b64encode(b"RIFF-audio-fixture").decode()
    part = gemini_audio_part({"type": "input_audio", "input_audio": {"data": encoded, "format": fmt}})
    assert part == {"inlineData": {"mimeType": mime, "data": encoded}}


@pytest.mark.parametrize("audio", [None, {"data": "***", "format": "wav"},
                                   {"data": "", "format": "wav"},
                                   {"data": "YQ==", "format": "unknown"}])
def test_invalid_audio_refuses_instead_of_dropping_the_attachment(audio):
    with pytest.raises(ValueError):
        gemini_audio_part({"type": "input_audio", "input_audio": audio})
