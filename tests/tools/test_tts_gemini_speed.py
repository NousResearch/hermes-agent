"""Gemini has no rate parameter, so Hermes applies ``speed`` to the returned PCM on both paths."""

import base64
import json
import math
import shutil
import struct
import wave
from itertools import pairwise
from unittest.mock import MagicMock, patch

import pytest

from speech.synthesis.streaming import GeminiStreamer
from tools.tts_tool import _generate_gemini_tts

RATE, SECONDS, TONE_HZ = 24000, 2, 220
PCM = b"".join(struct.pack("<h", int(9000 * math.sin(2 * math.pi * TONE_HZ * i / RATE)))
               for i in range(RATE * SECONDS))

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _body(pcm):
    return {"candidates": [{"content": {"parts": [{"inlineData": {
        "mimeType": "audio/L16;codec=pcm;rate=24000", "data": base64.b64encode(pcm).decode()}}]}}]}


@pytest.fixture(autouse=True)
def gemini_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)


def _file_pcm(tmp_path, tts_config):
    out = tmp_path / "speech.wav"
    response = MagicMock(status_code=200)
    response.json.return_value = _body(PCM)
    with patch("requests.post", return_value=response):
        _generate_gemini_tts("Hi", str(out), tts_config)
    with wave.open(str(out), "rb") as audio:
        assert audio.getframerate() == RATE
        return audio.readframes(audio.getnframes())


def _stream_pcm(_tmp_path, tts_config):
    response = MagicMock()
    response.__enter__.return_value = response
    half = RATE * SECONDS  # bytes: an even split of the int16 samples
    response.iter_lines.return_value = [
        "data: " + json.dumps(_body(part)) for part in (PCM[:half], PCM[half:])]
    with patch("requests.post", return_value=response):
        return b"".join(GeminiStreamer(tts_config, tts_config.get("gemini") or {}).stream("Hi"))


@needs_ffmpeg
@pytest.mark.parametrize("synthesize", [_file_pcm, _stream_pcm])
@pytest.mark.parametrize("tts_config, speed", [
    ({"speed": 1.25}, 1.25),
    ({"speed": 3.0, "gemini": {"speed": 0.5}}, 0.5),
    ({"gemini": {"speed": 9}}, 4.0),
])
def test_speed_changes_duration_but_not_pitch(tmp_path, synthesize, tts_config, speed):
    pcm = synthesize(tmp_path, tts_config)
    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
    assert len(samples) / RATE == pytest.approx(SECONDS / speed, abs=0.1)
    middle = samples[len(samples) // 4:3 * len(samples) // 4]
    crossings = sum(a < 0 <= b for a, b in pairwise(middle))
    assert crossings * RATE / len(middle) == pytest.approx(TONE_HZ, rel=0.05)


@pytest.mark.parametrize("synthesize", [_file_pcm, _stream_pcm])
def test_normal_speed_leaves_audio_untouched(tmp_path, synthesize):
    with patch("speech.synthesis.delivery.subprocess.run") as run:
        assert synthesize(tmp_path, {}) == PCM
    run.assert_not_called()


@pytest.mark.parametrize("synthesize", [_file_pcm, _stream_pcm])
def test_missing_ffmpeg_still_speaks_at_normal_speed(tmp_path, synthesize):
    with patch("speech.synthesis.delivery.shutil.which", return_value=None):
        assert synthesize(tmp_path, {"speed": 1.25}) == PCM
