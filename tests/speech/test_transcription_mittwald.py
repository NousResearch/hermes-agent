"""Tests for the mittwald AI Hosting STT provider.

``_transcribe_mittwald`` resolves credentials/base URL and then delegates to
``_transcribe_openai``. These pin the STT-specific gating (an unset
MITTWALD_LLM_API_KEY refuses dispatch), the delegation happy path, and the
base-URL override precedence; the shared OpenAI-SDK behaviour is covered by
``tests/tools/test_transcription.py``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def fake_openai():
    """OpenAI SDK stub recording the client kwargs and the transcription call."""
    captured: dict = {}

    class _FakeClient:
        def __init__(self, api_key=None, base_url=None, timeout=None, max_retries=None):
            captured["api_key"] = api_key
            captured["base_url"] = base_url
            transcriptions = MagicMock()

            def _create(**kwargs):
                captured["create_kwargs"] = kwargs
                return MagicMock(text="ok")

            transcriptions.create = _create
            self.audio = MagicMock(transcriptions=transcriptions)

        def close(self):
            pass

    module = MagicMock()
    module.OpenAI = _FakeClient
    module.APIError = Exception
    module.APIConnectionError = ConnectionError
    module.APITimeoutError = TimeoutError
    module.BadRequestError = type("BadRequestError", (Exception,), {})
    return module, captured


def test_get_provider_gating_keys_on_mittwald_api_key(monkeypatch):
    """Explicit-provider gate: MITTWALD_LLM_API_KEY presence flips ``mittwald`` on/off."""
    monkeypatch.delenv("MITTWALD_LLM_API_KEY", raising=False)
    from speech.transcription.transcriber import _get_provider
    assert _get_provider({"provider": "mittwald"}) == "none"
    monkeypatch.setenv("MITTWALD_LLM_API_KEY", "test-key")
    assert _get_provider({"provider": "mittwald"}) == "mittwald"


def test_missing_key_is_an_error_not_a_silent_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("MITTWALD_LLM_API_KEY", raising=False)
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"\x00" * 16)
    with patch("speech.transcription.transcriber._load_stt_config", return_value={}):
        from speech.transcription.transcriber import _transcribe_mittwald
        result = _transcribe_mittwald(str(audio), "whisper-large-v3-turbo")
    assert result["success"] is False
    assert "MITTWALD_LLM_API_KEY" in result["error"]


def test_delegates_to_openai_handler_with_mittwald_creds(monkeypatch, tmp_path, fake_openai):
    """Happy path: EU endpoint + key on the client, ``provider="mittwald"`` on the result."""
    monkeypatch.setenv("MITTWALD_LLM_API_KEY", "test-key")
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"\x00" * 16)
    module, captured = fake_openai

    with patch.dict("sys.modules", {"openai": module}), \
         patch("speech.transcription.transcriber._load_stt_config", return_value={}):
        from speech.transcription.transcriber import _transcribe_mittwald
        result = _transcribe_mittwald(str(audio), "whisper-large-v3-turbo")

    assert result["success"] is True
    assert result["provider"] == "mittwald"
    assert captured["base_url"] == "https://llm.aihosting.mittwald.de/v1"
    assert captured["api_key"] == "test-key"
    # Only json/verbose_json are served, and the shared handler already picks json
    # for everything but whisper-1.
    assert captured["create_kwargs"]["response_format"] == "json"
    assert captured["create_kwargs"]["model"] == "whisper-large-v3-turbo"


@pytest.mark.parametrize(("section", "env_values", "expected"), [
    ({"base_url": "https://config.example/v1/"},
     {"MITTWALD_STT_BASE_URL": "https://stt.example/v1", "MITTWALD_BASE_URL": "https://provider.example/v1"},
     "https://config.example/v1"),
    ({}, {"MITTWALD_STT_BASE_URL": "https://stt.example/v1", "MITTWALD_BASE_URL": "https://provider.example/v1"},
     "https://stt.example/v1"),
    ({}, {"MITTWALD_BASE_URL": "https://provider.example/v1"}, "https://provider.example/v1"),
    ({}, {}, "https://llm.aihosting.mittwald.de/v1"),
])
def test_base_url_precedence(monkeypatch, tmp_path, fake_openai, section, env_values, expected):
    monkeypatch.setenv("MITTWALD_LLM_API_KEY", "test-key")
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"\x00" * 16)
    module, captured = fake_openai
    for name in ("MITTWALD_STT_BASE_URL", "MITTWALD_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env_values.items():
        monkeypatch.setenv(name, value)

    with patch.dict("sys.modules", {"openai": module}), \
         patch("speech.transcription.transcriber._load_stt_config", return_value={"mittwald": section}):
        from speech.transcription.transcriber import _transcribe_mittwald
        _transcribe_mittwald(str(audio), "whisper-large-v3-turbo")

    assert captured["base_url"] == expected


def test_ai_api_key_alias_resolves_after_the_primary(monkeypatch, tmp_path, fake_openai):
    monkeypatch.delenv("MITTWALD_LLM_API_KEY", raising=False)
    monkeypatch.setenv("MITTWALD_AI_API_KEY", "alias-key")
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"\x00" * 16)
    module, captured = fake_openai

    with patch.dict("sys.modules", {"openai": module}), \
         patch("speech.transcription.transcriber._load_stt_config", return_value={}):
        from speech.transcription.transcriber import _transcribe_mittwald
        _transcribe_mittwald(str(audio), "whisper-large-v3-turbo")
        assert captured["api_key"] == "alias-key"
        monkeypatch.setenv("MITTWALD_LLM_API_KEY", "primary-key")
        _transcribe_mittwald(str(audio), "whisper-large-v3-turbo")

    assert captured["api_key"] == "primary-key"


def test_direct_client_config_serves_mittwald(monkeypatch):
    import speech.transcription.transcriber as tt
    from speech.voice.client_config import _resolve_stt_client_config

    config = {"provider": "mittwald", "mittwald": {}}
    monkeypatch.setenv("MITTWALD_LLM_API_KEY", "test-key")
    monkeypatch.setattr(tt, "_load_stt_config", lambda: config)
    monkeypatch.setattr(tt, "is_stt_enabled", lambda _config: True)
    monkeypatch.setattr(tt, "_get_provider", lambda _config: config["provider"])
    monkeypatch.setattr(tt, "_is_local_stt_provider", lambda *_args: False)
    monkeypatch.setattr(tt, "_resolve_stt_language", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("hermes_cli.config.get_env_value", lambda _name: None)

    result = _resolve_stt_client_config()

    assert result["mode"] == "direct"
    assert result["base_url"] == "https://llm.aihosting.mittwald.de/v1"
    assert result["model"] == "whisper-large-v3-turbo"
    assert result["label"] == "mittwald AI Hosting"


def test_language_is_sent_as_iso_639_1(monkeypatch, tmp_path, fake_openai):
    """The transcription endpoint takes ISO codes (unlike mittwald's TTS side)."""
    monkeypatch.setenv("MITTWALD_LLM_API_KEY", "test-key")
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"\x00" * 16)
    module, captured = fake_openai

    with patch.dict("sys.modules", {"openai": module}), \
         patch("speech.transcription.transcriber._load_stt_config", return_value={}):
        from speech.transcription.transcriber import _transcribe_mittwald
        _transcribe_mittwald(str(audio), "whisper-large-v3-turbo", language="de")

    assert captured["create_kwargs"]["language"] == "de"


def test_dispatcher_routes_the_builtin_name(monkeypatch, tmp_path):
    """``mittwald`` is a built-in name, so ``_dispatch_stt_provider`` resolves the handler
    by convention instead of falling through to the command/plugin layers."""
    from speech.transcription.settings import BUILTIN_STT_PROVIDERS
    import speech.transcription.transcriber as tt

    assert "mittwald" in BUILTIN_STT_PROVIDERS
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"\x00" * 16)
    calls: dict = {}

    def _fake(file_path, model_name, *, language=None, prompt=None):
        calls.update(model=model_name, language=language)
        return {"success": True, "transcript": "ok", "provider": "mittwald"}

    monkeypatch.setattr(tt, "_transcribe_mittwald", _fake)
    result = tt._dispatch_stt_provider(str(audio), "mittwald", {"mittwald": {"language": "de"}})

    assert result["provider"] == "mittwald"
    # Default model comes from the built-in model table, not from the handler's own fallback.
    # ``language`` stays None without a pre_transcription hook by design — the backend does its
    # own stt.<provider>.language resolution (covered by test_language_is_sent_as_iso_639_1).
    assert calls == {"model": "whisper-large-v3-turbo", "language": None}


def test_prompt_is_capped_like_the_other_whisper_backends():
    """mittwald serves whisper-large-v3-turbo, which only conditions on the last ~224 tokens."""
    from speech.transcription.command import (
        _PROMPT_CHARS_PER_TOKEN, _WHISPER_PROMPT_TOKEN_CAP, _enforce_prompt_length_limit)

    max_chars = _WHISPER_PROMPT_TOKEN_CAP * _PROMPT_CHARS_PER_TOKEN
    prompt = "x" * (max_chars + 50)
    capped = _enforce_prompt_length_limit(prompt, "mittwald")
    assert capped is not None and len(capped) == max_chars


def test_provider_gate_accepts_the_alias_key(monkeypatch):
    """Same contract on the STT side: the explicit-selection gate must not reject a key the
    handler would happily use."""
    monkeypatch.delenv("MITTWALD_LLM_API_KEY", raising=False)
    monkeypatch.setenv("MITTWALD_AI_API_KEY", "alias-key")
    from speech.transcription.transcriber import _get_provider
    assert _get_provider({"provider": "mittwald"}) == "mittwald"


def test_configured_cohere_model_reaches_the_handler(monkeypatch, tmp_path):
    """``stt.mittwald.model: cohere-transcribe-03-2026`` is sent as-is, not swapped for the Whisper default."""
    import speech.transcription.transcriber as tt

    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"\x00" * 16)
    calls: dict = {}

    def _fake(file_path, model_name, *, language=None, prompt=None):
        calls["model"] = model_name
        return {"success": True, "transcript": "ok", "provider": "mittwald"}

    monkeypatch.setattr(tt, "_transcribe_mittwald", _fake)
    tt._dispatch_stt_provider(str(audio), "mittwald", {"mittwald": {"model": "cohere-transcribe-03-2026"}})

    assert calls == {"model": "cohere-transcribe-03-2026"}
