"""Whole-file speed mode through the public TTS tool with synthetic audio."""

from itertools import pairwise
import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from hermes_cli.config import atomic_config_write
from hermes_platform.resolver import locate_command
from speech.synthesis import delivery, openai_compatible, openai_realtime
from tools import tts_tool


class _RetiredModelError(RuntimeError):
    status_code = 404


def _write_tts_config(tmp_path, monkeypatch, config):
    profile = tmp_path / "profile"
    profile.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(profile))
    atomic_config_write(profile / "config.yaml", {"tts": config})


@pytest.fixture
def openai_transport(monkeypatch):
    client = Mock()

    def write_wav(path):
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\x01\x00" * 240)

    client.audio.speech.create.return_value.stream_to_file.side_effect = write_wav
    realtime = Mock(return_value=(b"\x01\x00" * 240,))
    monkeypatch.setattr(tts_tool, "_import_openai_client", lambda: lambda **_kwargs: client)
    monkeypatch.setattr(openai_compatible, "_resolve_openai_audio_client_config",
                        lambda: ("synthetic-test-key", None, False))
    monkeypatch.setattr(openai_realtime, "_refused", set())
    monkeypatch.setattr(openai_realtime, "stream_realtime_pcm", realtime)
    return client, realtime


def _configure_openai(tmp_path, monkeypatch, client, route, mode, speed=1.5):
    model = openai_realtime.REALTIME_SPEECH_MODEL if route == "direct realtime" else "gpt-4o-mini-tts"
    if route == "realtime fallback":
        client.audio.speech.create.side_effect = _RetiredModelError("Synthetic retired speech model")
    config = {"model": model}
    if mode is not None:
        config["speed_mode"] = mode
    _write_tts_config(tmp_path, monkeypatch, {"provider": "openai", "speed": speed, "openai": config})


@pytest.mark.parametrize("route", ["sdk", "direct realtime", "realtime fallback"])
@pytest.mark.parametrize("mode", [None, "forward", "local"])
def test_whole_file_speed_is_applied_once(tmp_path, monkeypatch, openai_transport, route, mode):
    client, realtime = openai_transport
    _configure_openai(tmp_path, monkeypatch, client, route, mode, speed=1.5)
    output = tmp_path / "speech.wav"
    tempo = Mock(side_effect=lambda path, _speed: path)
    monkeypatch.setattr(tts_tool, "_apply_local_tempo", tempo)

    result = json.loads(tts_tool.text_to_speech_tool("Synthetic test", output_path=str(output)))

    assert result["success"], result
    assert Path(result["file_path"]) == output
    assert output.read_bytes().startswith(b"RIFF")
    endpoint_speed = 1.0 if mode == "local" else 1.5
    if route == "direct realtime":
        client.audio.speech.create.assert_not_called()
    else:
        client.audio.speech.create.assert_called_once()
        request = client.audio.speech.create.call_args.kwargs
        if mode == "local":
            assert "speed" not in request
        else:
            assert request["speed"] == endpoint_speed
    if route == "sdk":
        realtime.assert_not_called()
    else:
        realtime.assert_called_once()
        request = realtime.call_args.kwargs
        assert request["model"] == openai_realtime.REALTIME_SPEECH_MODEL
        assert request["speed"] == endpoint_speed
    if mode == "local":
        tempo.assert_called_once_with(str(output), 1.5)
    else:
        tempo.assert_not_called()


def test_deepinfra_forwards_its_speed_with_openai_local_mode(tmp_path, monkeypatch, openai_transport):
    client, realtime = openai_transport
    _write_tts_config(tmp_path, monkeypatch, {
        "provider": "deepinfra",
        "openai": {"speed_mode": "local", "speed": 0.5},
        "deepinfra": {"model": "example/speech", "speed": 1.8},
    })
    monkeypatch.setattr(tts_tool, "_resolve_provider_key", lambda *_args: "synthetic-deepinfra-key")
    tempo = Mock()
    monkeypatch.setattr(tts_tool, "_apply_local_tempo", tempo)

    result = json.loads(tts_tool.text_to_speech_tool("Synthetic test", output_path=str(tmp_path / "speech.wav")))

    assert result["success"], result
    client.audio.speech.create.assert_called_once()
    assert client.audio.speech.create.call_args.kwargs["speed"] == 1.8
    realtime.assert_not_called()
    tempo.assert_not_called()


@pytest.mark.parametrize("route", ["sdk", "direct realtime", "realtime fallback"])
@pytest.mark.parametrize("existing_destination", [False, True])
def test_tempo_failure_protects_existing_audio_and_cleans_generated_files(
    tmp_path, monkeypatch, openai_transport, route, existing_destination,
):
    client, _realtime = openai_transport
    _configure_openai(tmp_path, monkeypatch, client, route, "local")
    output = tmp_path / "speech.wav"
    original_audio = b"Pre-existing audio"
    if existing_destination:
        output.write_bytes(original_audio)

    def fail_ffmpeg(_program, args, **_kwargs):
        Path(args[-1]).write_bytes(b"Partial conversion")
        return subprocess.CompletedProcess(args, 1, stderr=b"Synthetic FFmpeg failure")

    run_ffmpeg = Mock(side_effect=fail_ffmpeg)
    monkeypatch.setattr(delivery, "locate_command", lambda _name: SimpleNamespace(command=("ffmpeg",)))
    monkeypatch.setattr(delivery, "_ffmpeg_run", run_ffmpeg)

    result = json.loads(tts_tool.text_to_speech_tool("Synthetic test", output_path=str(output)))

    assert not result["success"]
    assert "Synthetic FFmpeg failure" in result["error"]
    run_ffmpeg.assert_called_once()
    if existing_destination:
        assert output.read_bytes() == original_audio
    else:
        assert not output.exists()
    assert {path.name for path in tmp_path.iterdir() if path.is_file()} == (
        {output.name} if existing_destination else set())


def test_normal_speed_needs_no_ffmpeg_and_leaves_file_unchanged(tmp_path):
    output = tmp_path / "speech.wav"
    output.write_bytes(b"original")
    with patch("speech.synthesis.delivery.locate_command") as lookup:
        assert delivery._apply_local_tempo(str(output), 1.0) == str(output)
    lookup.assert_not_called()
    assert output.read_bytes() == b"original"


@pytest.mark.parametrize("speed", [0.25, 1.5, 4.0])
def test_realtime_file_changes_duration_without_shifting_pitch(tmp_path, monkeypatch, openai_transport, speed):
    if not locate_command("ffmpeg").command:
        pytest.skip("ffmpeg not installed")
    client, realtime = openai_transport
    _configure_openai(tmp_path, monkeypatch, client, "direct realtime", "local", speed=speed)
    sample_rate, seconds, frequency = openai_realtime.REALTIME_SAMPLE_RATE, 2, 440
    output = tmp_path / "tone.wav"
    samples = [int(12000 * math.sin(2 * math.pi * frequency * i / sample_rate))
               for i in range(sample_rate * seconds)]
    realtime.return_value = (struct.pack(f"<{len(samples)}h", *samples),)

    result = json.loads(tts_tool.text_to_speech_tool("Synthetic test", output_path=str(output)))

    assert result["success"], result
    assert realtime.call_args.kwargs["speed"] == 1.0
    with wave.open(str(output), "rb") as audio:
        assert audio.getframerate() == sample_rate
        frames = audio.getnframes()
        processed = struct.unpack(f"<{frames}h", audio.readframes(frames))
    assert frames / sample_rate == pytest.approx(seconds / speed, abs=0.12)
    middle = processed[frames // 4:3 * frames // 4]
    crossings = sum(a <= 0 < b for a, b in pairwise(middle))
    assert crossings * sample_rate / len(middle) == pytest.approx(frequency, abs=10)
    assert not list(tmp_path.glob(".*.atempo.wav"))
