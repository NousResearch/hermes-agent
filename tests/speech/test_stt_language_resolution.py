"""Tests for the unified STT language resolution (_resolve_stt_language).

Class-level contract: EVERY provider resolves its language hint through one
helper with the order:

    stt.<provider>.language > stt.language (global) > HERMES_LOCAL_STT_LANGUAGE > None

Regression coverage for the "STT transcribes the wrong language" issue class
(#55551, #50181 and siblings):
  - xAI no longer silently forces "en" when nothing is configured
  - the global ``stt.language`` key reaches every provider
  - per-provider language still wins over the global key
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from speech.transcription.transcriber import _resolve_stt_language


@pytest.fixture(autouse=True)
def _clear_lang_env(monkeypatch):
    monkeypatch.delenv("HERMES_LOCAL_STT_LANGUAGE", raising=False)


class TestResolveSttLanguage:
    def test_provider_language_wins(self):
        cfg = {"language": "en", "groq": {"language": "he"}}
        assert _resolve_stt_language("groq", cfg) == "he"

    def test_value_is_stripped(self):
        cfg = {"language": " ja "}
        assert _resolve_stt_language("local", cfg) == "ja"


class TestXaiNoForcedEnglish:
    """xAI previously defaulted language to "en" — auto-detect must be the default."""

    def test_no_language_sent_by_default(self, tmp_path, monkeypatch):
        import speech.transcription.transcriber as tt
        audio = tmp_path / "a.ogg"
        audio.write_bytes(b"x")
        captured = {}

        class _Resp:
            status_code = 200

            @staticmethod
            def json():
                return {"text": "hola", "language": "es", "duration": 1.0}

        import requests as _requests

        def fake_post(url, **kwargs):
            captured["data"] = kwargs.get("data")
            return _Resp()

        monkeypatch.setattr(_requests, "post", fake_post)
        with patch.object(tt, "_load_stt_config", return_value={}), \
             patch("hermes_cli.auth_xai.resolve_xai_http_credentials",
                   return_value={"api_key": "xai-test", "base_url": "https://api.x.ai/v1"}):
            result = tt._transcribe_xai(str(audio), "grok-stt")

        assert result["success"] is True
        assert "language" not in (captured["data"] or {}), \
            "xAI must auto-detect when no language is configured (was forced to 'en')"
        # /v1/stt returns HTTP 400 for format=true without a language, so auto-detect drops it.
        assert "format" not in (captured["data"] or {}), \
            "format=true must not be sent without a language (xAI rejects it with HTTP 400)"

    def test_global_language_reaches_xai(self, tmp_path, monkeypatch):
        import speech.transcription.transcriber as tt
        audio = tmp_path / "a.ogg"
        audio.write_bytes(b"x")
        captured = {}

        class _Resp:
            status_code = 200

            @staticmethod
            def json():
                return {"text": "ok", "language": "he", "duration": 1.0}

        import requests as _requests

        monkeypatch.setattr(
            _requests, "post",
            lambda url, **kw: captured.update(data=kw.get("data")) or _Resp(),
        )
        with patch.object(tt, "_load_stt_config", return_value={"language": "he"}), \
             patch("hermes_cli.auth_xai.resolve_xai_http_credentials",
                   return_value={"api_key": "xai-test", "base_url": "https://api.x.ai/v1"}):
            result = tt._transcribe_xai(str(audio), "grok-stt")

        assert result["success"] is True
        assert captured["data"]["language"] == "he"


@pytest.mark.parametrize(("hint", "expected"), [("ko", ["ko"]), (" en, ko, ", ["en", "ko"])])
class TestOpenAILanguageList:
    """OpenAI's list-taking models get one code per item; "en, ko" as one item is an HTTP 400."""

    def test_file_transcription(self, tmp_path, hint, expected):
        import speech.transcription.transcriber as tt
        audio = tmp_path / "a.wav"
        audio.write_bytes(b"x")
        client = MagicMock()
        client.audio.transcriptions.create.return_value = MagicMock(text="ok")
        with patch.object(tt, "_HAS_OPENAI", True), \
             patch.object(tt, "_load_stt_config", return_value={"language": hint}), \
             patch("openai.OpenAI", return_value=client):
            result = tt._transcribe_openai(
                str(audio), "gpt-transcribe", api_key="sk-test", base_url="https://api.openai.com/v1")

        assert result["success"] is True
        kwargs = client.audio.transcriptions.create.call_args.kwargs
        assert kwargs["extra_body"] == {"languages": expected}

    @pytest.mark.parametrize("model", ["gpt-live-transcribe", "gpt-transcribe"])
    def test_live_transcription(self, model, hint, expected):
        from speech.transcription.streaming import OpenAIRealtimeSession
        ws = MagicMock()
        OpenAIRealtimeSession("sk-test", "https://api.openai.com/v1", model, hint, None)._open(ws)

        session = json.loads(ws.send.call_args.args[0])["session"]
        assert session["audio"]["input"]["transcription"] == {"model": model, "languages": expected}


def test_an_engine_that_takes_one_language_detects_when_several_are_named(tmp_path, monkeypatch):
    """"en, ko" as one code is refused by the provider, and forcing the first would garble the other."""
    import speech.transcription.transcriber as tt
    from speech.transcription import cloud
    from speech.transcription.local import build_local_transcribe_kwargs
    from speech.transcription.streaming import ElevenLabsRealtimeSession, XAIStreamingSession

    sent = []
    monkeypatch.setattr(tt, "_load_stt_config", lambda: {"language": "en, ko"})
    monkeypatch.setattr(cloud, "_post_audio_multipart", lambda _url, _headers, _path, data: sent.append(data))
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key")
    monkeypatch.setenv("XAI_API_KEY", "key")
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    cloud._transcribe_elevenlabs(str(audio), "scribe_v2")
    cloud._transcribe_xai(str(audio), "grok-voice-transcribe-2.0")
    assert len(sent) == 2 and not any({"language", "language_code", "format"} & set(data) for data in sent)

    assert "language" not in build_local_transcribe_kwargs({"language": "en, ko"})
    assert build_local_transcribe_kwargs({"language": "ko"})["language"] == "ko"
    for session in (XAIStreamingSession("k", "https://x.test/v1", "m", "en, ko"),
                    ElevenLabsRealtimeSession("k", "https://x.test/v1", "en, ko")):
        assert "language" not in session.url
