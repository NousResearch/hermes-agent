"""Local Whisper on a machine without the NVIDIA CUDA libraries (cuBLAS/cuDNN).

A fake faster-whisper whose CUDA device raises the Windows missing-DLL error, at load or on the
first decode (faster-whisper decodes lazily while segments are iterated). Contract: transcription
succeeds on CPU int8, CUDA is tried once per process, the fallback is logged once.
"""

import logging
import struct
import sys
import types
import wave
from types import SimpleNamespace

import pytest

from speech.transcription import local
import speech.transcription.transcriber as tr

_MISSING_DLL = "Library cublas64_12.dll is not found or cannot be loaded"


def _fake_faster_whisper(fail_at: str, attempts: list):
    class WhisperModel:
        supported_languages = ["en"]

        def __init__(self, name, device="auto", compute_type="auto", **_):
            attempts.append(device)
            self.on_gpu = device != "cpu"
            if self.on_gpu and fail_at == "load":
                raise RuntimeError(_MISSING_DLL)

        def transcribe(self, path, **_):
            def segments():
                if self.on_gpu:
                    raise RuntimeError(_MISSING_DLL)
                yield SimpleNamespace(text="hello from the cpu", no_speech_prob=0.0, avg_logprob=-0.1)
            return segments(), SimpleNamespace(language="en", duration=1.0)

    module = types.ModuleType("faster_whisper")
    module.__dict__["WhisperModel"] = WhisperModel
    return module


@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(struct.pack("<16000h", *([0] * 16000)))
    return str(path)


@pytest.fixture
def no_cuda_host(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text("stt:\n  provider: local\n  local:\n    vad: false\n")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(tr, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(local, "_should_force_faster_whisper_cpu", lambda: False)
    monkeypatch.setattr(local, "_cuda_unusable", None, raising=False)
    monkeypatch.setattr(tr, "_local_model", None)
    monkeypatch.setattr(tr, "_local_model_name", None)


@pytest.mark.parametrize("fail_at", ["load", "first_transcribe"])
def test_missing_cuda_libs_fall_back_to_cpu_once_per_process(no_cuda_host, wav, monkeypatch, caplog, fail_at):
    attempts: list = []
    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_faster_whisper(fail_at, attempts))

    with caplog.at_level(logging.WARNING):
        first = tr._transcribe_local(wav, "base")
        tr._unload_local_model()  # an idle unload: the next message loads the model again
        second = tr._transcribe_local(wav, "base")

    assert first["success"] and second["success"], (first, second)
    assert first["transcript"] == "hello from the cpu"
    assert [d for d in attempts if d != "cpu"] == ["auto"]  # CUDA tried once, then remembered
    fallback_logs = [r for r in caplog.records if "cublas64_12.dll" in r.getMessage()]
    assert len(fallback_logs) == 1
