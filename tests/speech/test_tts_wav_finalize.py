"""Regression tests for WAV-native TTS conversion to voice-bubble Ogg/Opus.

Regression for #173860. A plain ffmpeg conversion lets the current ffmpeg
choose FLAC as the Ogg codec, while Telegram and WhatsApp voice bubbles need
Opus inside the Ogg container.
"""

import io
import shutil
import subprocess
import wave

import pytest

from speech.synthesis import delivery


def _wav_bytes(*, sample_rate: int = 16000, duration_ms: int = 100) -> bytes:
    frame_count = sample_rate * duration_ms // 1000
    target = io.BytesIO()
    with wave.open(target, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * frame_count)
    return target.getvalue()


def test_finalize_wav_to_ogg_requests_opus_codec(tmp_path, monkeypatch):
    wav_path = tmp_path / "voice.wav"
    output_path = tmp_path / "voice.ogg"
    wav_path.write_bytes(b"wav fixture")
    calls = []

    def fake_ffmpeg(ffmpeg, args, **kwargs):
        calls.append((ffmpeg, args, kwargs))
        output_path.write_bytes(b"OggS\x00\x02")
        return subprocess.CompletedProcess([ffmpeg, *args], 0)

    monkeypatch.setattr(delivery.shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(delivery, "_ffmpeg_run", fake_ffmpeg)

    assert delivery._finalize_wav_output(str(wav_path), str(output_path)) == str(
        output_path
    )
    assert not wav_path.exists()
    assert len(calls) == 1
    args = calls[0][1]
    assert args[args.index("-i") + 1] == str(wav_path)
    assert args[-1] == str(output_path)
    assert delivery._OPUS_VOICE_ARGS == args[args.index("-acodec") : args.index("-y")]


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="requires ffmpeg and ffprobe",
)
def test_finalize_wav_to_ogg_contains_opus_when_ffmpeg_is_available(tmp_path):
    wav_path = tmp_path / "voice.wav"
    output_path = tmp_path / "voice.ogg"
    wav_path.write_bytes(_wav_bytes())

    delivery._finalize_wav_output(str(wav_path), str(output_path))
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(output_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert probe.stdout.strip() == "opus"


def test_finalize_wav_to_non_ogg_keeps_default_codec_args(tmp_path, monkeypatch):
    wav_path = tmp_path / "voice.wav"
    output_path = tmp_path / "voice.mp3"
    wav_path.write_bytes(b"wav fixture")
    calls = []

    def fake_ffmpeg(ffmpeg, args, **kwargs):
        calls.append(args)
        output_path.write_bytes(b"mp3 fixture")
        return subprocess.CompletedProcess([ffmpeg, *args], 0)

    monkeypatch.setattr(delivery.shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(delivery, "_ffmpeg_run", fake_ffmpeg)

    delivery._finalize_wav_output(str(wav_path), str(output_path))
    assert "-acodec" not in calls[0]
    assert calls[0][-1] == str(output_path)
