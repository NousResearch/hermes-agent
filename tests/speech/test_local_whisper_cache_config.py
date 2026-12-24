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


def test_cpu_fallback_keeps_the_requested_auto_identity(cache):
    automatic = tr._get_or_load_local_model("base", {})
    fallback = tr._replace_cached_model_on_cpu("base")
    assert fallback is not automatic
    assert fallback.device == "cpu"
    assert tr._get_or_load_local_model("base", {}) is fallback
    assert len(cache) == 2
    explicit = tr._get_or_load_local_model("base", {"device": "cpu", "compute_type": "float32"})
    assert explicit is not fallback
    assert cache[-1] == ("base", "cpu", "float32")
