"""``tts.fallback_provider``: a failing built-in engine retries once on the named built-in."""
import binascii
import json

import pytest

from tools import tts_tool


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake(engine, text, file_str, tts_config, instructions):
        seen.append(engine)
        if engine == "gemini":
            raise tts_config.get("_raise", RuntimeError("Gemini TTS API error (HTTP 429)"))

    monkeypatch.setattr(tts_tool, "_run_builtin_engine", fake)
    return seen


def test_runtime_failure_falls_back(calls):
    tts_tool._synthesize_builtin("gemini", "hola", "/tmp/x.mp3", {"fallback_provider": "edge"}, None)
    assert calls == ["gemini", "edge"]


def test_no_fallback_configured_raises(calls):
    with pytest.raises(RuntimeError):
        tts_tool._synthesize_builtin("gemini", "hola", "/tmp/x.mp3", {}, None)
    assert calls == ["gemini"]


def test_configuration_error_is_not_masked(calls):
    with pytest.raises(ValueError):
        tts_tool._synthesize_builtin(
            "gemini", "hola", "/tmp/x.mp3", {"fallback_provider": "edge", "_raise": ValueError("no key")}, None)
    assert calls == ["gemini"]


@pytest.mark.parametrize("broken", [json.JSONDecodeError("bad", "x", 0), binascii.Error("bad padding")])
def test_broken_response_body_falls_back(calls, broken):
    tts_tool._synthesize_builtin(
        "gemini", "hola", "/tmp/x.mp3", {"fallback_provider": "edge", "_raise": broken}, None)
    assert calls == ["gemini", "edge"]


@pytest.mark.parametrize("fallback", ["gemini", "not-a-provider", ""])
def test_same_or_unknown_fallback_raises(calls, fallback):
    with pytest.raises(RuntimeError):
        tts_tool._synthesize_builtin("gemini", "hola", "/tmp/x.mp3", {"fallback_provider": fallback}, None)
    assert calls == ["gemini"]


def test_success_never_touches_the_fallback(calls):
    tts_tool._synthesize_builtin("edge", "hola", "/tmp/x.mp3", {"fallback_provider": "gemini"}, None)
    assert calls == ["edge"]
