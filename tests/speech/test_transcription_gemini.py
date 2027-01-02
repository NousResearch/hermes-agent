"""Gemini Transcribe STT provider: credential gate and the Interactions wire shape."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch


def test_get_provider_gating_keys_on_gemini_or_google_api_key(monkeypatch):
    """Explicit ``provider: gemini`` resolves only with GEMINI_API_KEY or GOOGLE_API_KEY."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from speech.transcription.transcriber import _get_provider
    assert _get_provider({"provider": "gemini"}) == "none"
    monkeypatch.setenv("GOOGLE_API_KEY", "g-key")
    assert _get_provider({"provider": "gemini"}) == "gemini"


def test_posts_inline_audio_and_reads_model_output_text(monkeypatch, tmp_path):
    """One POST /interactions with base64 audio + container MIME, language + smart mode in
    transcription_config, transcript joined from the ``model_output`` text parts."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    audio = tmp_path / "note.ogg"
    audio.write_bytes(b"OggS" + b"\x00" * 12)
    response = MagicMock(status_code=200)
    response.json.return_value = {"status": "completed", "steps": [
        {"type": "user_input", "content": [{"type": "text", "text": "ignored"}]},
        {"type": "model_output", "content": [{"type": "text", "text": " Invite Bob and Carol. "}]}]}
    stt_config = {"language": "en", "gemini": {"mode": "smart"}}
    with patch("requests.post", return_value=response) as post, \
         patch("speech.transcription.transcriber._load_stt_config", return_value=stt_config):
        from speech.transcription.transcriber import _dispatch_stt_provider
        result = _dispatch_stt_provider(str(audio), "gemini", stt_config)

    assert result == {"success": True, "transcript": "Invite Bob and Carol.", "provider": "gemini"}
    url, kwargs = post.call_args.args[0], post.call_args.kwargs
    assert url == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert kwargs["headers"]["x-goog-api-key"] == "test-key"
    body = json.loads(kwargs["data"])
    assert body["model"] == "gemini-transcribe-1"
    assert body["input"][0]["type"] == "audio" and body["input"][0]["mime_type"] == "audio/ogg"
    assert body["generation_config"] == {"transcription_config": {"language_codes": ["en"], "mode": "smart"}}


def test_saved_config_yaml_reaches_the_gemini_request(monkeypatch, tmp_path):
    """Gemini model, language and smart mode written to config.yaml reach the wire through
    ``transcribe_audio`` and the real config loader; only the HTTP POST is mocked."""
    import wave
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "saved-key")
    monkeypatch.delenv("HERMES_LOCAL_STT_LANGUAGE", raising=False)
    (tmp_path / "config.yaml").write_text(
        "stt:\n  provider: gemini\n  language: en\n"
        "  gemini:\n    model: gemini-transcribe-2-preview\n    language: de\n    mode: smart\n",
        encoding="utf-8")
    audio = tmp_path / "note.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000)
    response = MagicMock(status_code=200)
    response.json.return_value = {"status": "completed", "steps": [
        {"type": "model_output", "content": [{"type": "text", "text": "Hallo Welt."}]}]}
    with patch("requests.post", return_value=response) as post:
        from speech.transcription.transcriber import transcribe_audio
        result = transcribe_audio(str(audio))

    assert result["success"] is True and result["transcript"] == "Hallo Welt."
    assert result["provider"] == "gemini"
    body = json.loads(post.call_args.kwargs["data"])
    assert body["model"] == "gemini-transcribe-2-preview"
    assert body["input"][0]["mime_type"] == "audio/wav"
    assert body["generation_config"] == {"transcription_config": {"language_codes": ["de"], "mode": "smart"}}
