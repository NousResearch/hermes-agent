"""Local Whisper on a machine without the NVIDIA CUDA libraries (cuBLAS/cuDNN).

A fake faster-whisper whose CUDA device raises the Windows missing-DLL error, at load or on the
first decode (faster-whisper decodes lazily while segments are iterated). Contract: transcription
succeeds on CPU int8, CUDA is tried once per process, the fallback is logged once.
"""

import gc
import logging
import os
import struct
import sys
import types
import wave
import weakref
from pathlib import Path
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
    monkeypatch.setattr(local, "_cuda_faulted", {}, raising=False)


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


# CTranslate2's message for a CUDA context fault, with every library present (#172290).
_CUDA_FAULT = "CUDA failed with error unknown error"


class _GpuBuffer:
    """Stands in for a CTranslate2 StorageView left in the failed decode's frame."""


_GpuBuffer.__module__ = "ctranslate2._ext"


def _faulting_faster_whisper(error: str, loads: list, decodes: list, gpu_objects: list):
    class WhisperModel:
        supported_languages = ["en"]

        def __init__(self, name, device="auto", compute_type="auto", **_):
            self.device = device
            loads.append(device)
            if device != "cpu":
                gpu_objects.append(weakref.ref(self))

        def transcribe(self, path, **_):
            def segments():
                decodes.append(self.device)
                if self.device != "cpu":
                    encoder_output = _GpuBuffer()
                    gpu_objects.append(weakref.ref(encoder_output))
                    raise RuntimeError(error)
                yield SimpleNamespace(text="hello from the cpu", no_speech_prob=0.0, avg_logprob=-0.1)
            return segments(), SimpleNamespace(language="en", duration=1.0)

    module = types.ModuleType("faster_whisper")
    module.__dict__["WhisperModel"] = WhisperModel
    return module


@pytest.mark.parametrize("device,error,recovers", [
    ("auto", _CUDA_FAULT, True),
    ("cuda", _CUDA_FAULT, False),  # an explicit device keeps its error
    ("auto", "CUDA failed with error out of memory", False),  # control: an ordinary failure is unchanged
])
def test_cuda_fault_retires_the_model_without_freeing_it(no_cuda_host, wav, monkeypatch, device, error, recovers):
    config = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    config.write_text(f"stt:\n  provider: local\n  local:\n    vad: false\n    device: {device}\n")
    monkeypatch.setattr(tr.logger, "disabled", True)  # captured log records keep tracebacks, and so the model, alive
    loads, decodes, gpu_objects = [], [], []
    monkeypatch.setitem(sys.modules, "faster_whisper", _faulting_faster_whisper(error, loads, decodes, gpu_objects))

    results = [tr._transcribe_local(wav, "base") for _ in range(3)]
    tr._unload_local_model()  # an idle unload; switching the model drops the cached one the same way
    gc.collect()

    assert [r["success"] for r in results] == [recovers] * 3, results
    assert recovers or all(error in r["error"] for r in results)
    assert loads == ([device, "cpu"] if recovers else [device])
    faulted = error == _CUDA_FAULT
    # The faulted model decodes once and is never freed: freeing CUDA memory then can abort the process.
    assert decodes.count(device) == (1 if faulted else 3)
    assert [ref() is not None for ref in gpu_objects] == [faulted] * len(gpu_objects)
