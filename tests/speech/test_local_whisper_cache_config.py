"""Requested local Whisper options are cache identity, including after CPU fallback (#172289)."""

from types import SimpleNamespace

import pytest

from speech.transcription import lease
from speech.transcription import transcriber as tr


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(tr, "_local_model", None)
    monkeypatch.setattr(tr, "_local_model_name", None)
    monkeypatch.setattr(tr, "_local_model_key", None, raising=False)
    monkeypatch.setattr(tr, "_HAS_FASTER_WHISPER", True)
    calls = []

    def load(name, device="auto", compute_type="auto"):
        calls.append((name, device, compute_type))
        return SimpleNamespace(name=name, device=device, compute_type=compute_type)

    monkeypatch.setattr(tr, "_load_local_whisper_model", load)
    return calls


@pytest.mark.parametrize("first,second,reload", [
    ({"device": "cuda"}, {"device": "cpu"}, True),
    ({"device": "cpu", "compute_type": "int8"},
     {"device": "cpu", "compute_type": "float32"}, True),
    ({}, {"device": "auto", "compute_type": "auto"}, False),
    ({"language": "en"}, {"language": "de"}, False),
])
def test_warmup_honors_requested_load_options(cache, first, second, reload):
    initial = lease.warm_stt_provider({"local": {"model": "base", **first}}, "local")
    original = tr._local_model
    updated = lease.warm_stt_provider({"local": {"model": "base", **second}}, "local")
    assert initial["action"] == "loaded"
    assert updated["action"] == ("loaded" if reload else "cached")
    assert (tr._local_model is not original) == reload
    assert len(cache) == (2 if reload else 1)
    assert tr._get_or_load_local_model("base", second) is tr._local_model
    assert cache[-1] == ("base", second.get("device", "auto"), second.get("compute_type", "auto"))
    tr._unload_local_model()
    assert tr._get_or_load_local_model("base", second) is not original
    assert len(cache) == (3 if reload else 2)


def test_decode_fallback_keeps_nondefault_requested_identity(cache, monkeypatch, tmp_path):
    requested = {"device": "auto", "compute_type": "float16", "vad": False}
    monkeypatch.setattr(tr, "_load_stt_config", lambda: {"local": requested})

    def load(name, device="auto", compute_type="auto"):
        cache.append((name, device, compute_type))

        def transcribe(path, **kwargs):
            def segments():
                if device != "cpu":
                    raise RuntimeError("libcublas.so.12 cannot open shared object file")
                yield SimpleNamespace(text="cpu transcript", no_speech_prob=0.0, avg_logprob=-0.1)
            return segments(), SimpleNamespace(language="en", duration=1.0)

        return SimpleNamespace(device=device, compute_type=compute_type, transcribe=transcribe)

    monkeypatch.setattr(tr, "_load_local_whisper_model", load)
    first = tr._transcribe_local(str(tmp_path / "clip.wav"), "base")
    fallback = tr._local_model
    second = tr._transcribe_local(str(tmp_path / "clip.wav"), "base")
    assert first["success"] and second["success"], (first, second)
    assert first["transcript"] == second["transcript"] == "cpu transcript"
    assert tr._local_model is fallback
    assert fallback.device == "cpu"
    assert fallback.compute_type == "int8"
    assert cache == [("base", "auto", "float16"), ("base", "cpu", "int8")]
    explicit = tr._get_or_load_local_model("base", {"device": "cpu", "compute_type": "float32"})
    assert explicit is not fallback
    assert cache[-1] == ("base", "cpu", "float32")
