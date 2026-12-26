"""Tests for the Gradium TTS provider (REST one-shot, no SDK)."""

import io
import json
from unittest.mock import patch

import pytest
import requests


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("GRADIUM_API_KEY", raising=False)


def _fake_response(status_code=200, body=b"fake-audio", content_type="audio/wav"):
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = body
    resp.raw = io.BytesIO(body)  # streaming reader iterates raw
    resp.headers["Content-Type"] = content_type
    return resp


class TestGenerateGradiumTts:
    def test_missing_api_key_raises_value_error(self, tmp_path):
        from speech.synthesis.providers import _generate_gradium_tts

        with pytest.raises(ValueError, match="GRADIUM_API_KEY"):
            _generate_gradium_tts("Hello", str(tmp_path / "test.mp3"), {})

    def test_successful_generation(self, tmp_path, monkeypatch):
        from speech.synthesis.providers import _generate_gradium_tts

        monkeypatch.setenv("GRADIUM_API_KEY", "test-key")
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None, stream=None, **kw):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return _fake_response(body=b"fake-audio-bytes")

        output_path = str(tmp_path / "test.wav")
        with patch("requests.post", side_effect=fake_post):
            result = _generate_gradium_tts("Hello world", output_path, {})

        assert result == output_path
        assert (tmp_path / "test.wav").read_bytes() == b"fake-audio-bytes"
        assert captured["url"].endswith("/speech/tts")
        assert captured["headers"]["x-api-key"] == "test-key"
        assert captured["json"]["text"] == "Hello world"
        assert captured["json"]["only_audio"] is True
        assert captured["json"]["output_format"] == "wav"
        assert captured["json"]["voice_id"]  # default voice sent

    @pytest.mark.parametrize(
        "extension, expected_format",
        [(".ogg", "opus"), (".wav", "wav"), (".mp3", "wav"), (".flac", "wav")],
    )
    def test_format_from_extension(self, tmp_path, monkeypatch, extension, expected_format):
        from speech.synthesis.providers import _generate_gradium_tts

        monkeypatch.setenv("GRADIUM_API_KEY", "test-key")
        seen = {}

        def fake_post(url, headers=None, json=None, **kw):
            seen["fmt"] = json["output_format"]
            return _fake_response(body=b"data")

        with patch("requests.post", side_effect=fake_post):
            _generate_gradium_tts("Hi", str(tmp_path / f"test{extension}"), {})
        assert seen["fmt"] == expected_format

    def test_config_overrides(self, tmp_path, monkeypatch):
        from speech.synthesis.providers import _generate_gradium_tts

        monkeypatch.setenv("GRADIUM_API_KEY", "test-key")
        seen = {}

        def fake_post(url, headers=None, json=None, **kw):
            seen["url"] = url
            seen["json"] = json
            return _fake_response(body=b"data")

        config = {"gradium": {
            "voice_id": "CustomVoice123", "model": "default",
            "pronunciation_id": "dict123", "json_config": {"temp": 0.5},
            "base_url": "https://example.test/api/",
        }}
        with patch("requests.post", side_effect=fake_post):
            _generate_gradium_tts("Hi", str(tmp_path / "out.ogg"), config)

        assert seen["url"] == "https://example.test/api/speech/tts"
        assert seen["json"]["voice_id"] == "CustomVoice123"
        assert seen["json"]["model_name"] == "default"
        assert seen["json"]["pronunciation_id"] == "dict123"
        assert seen["json"]["json_config"] == {"temp": 0.5}
        assert seen["json"]["output_format"] == "opus"

    def test_http_error_surfaces_detail_without_key(self, tmp_path, monkeypatch):
        from speech.synthesis.providers import _generate_gradium_tts

        monkeypatch.setenv("GRADIUM_API_KEY", "secret-key-value")
        err = _fake_response(status_code=401, body=b'{"detail": "invalid api key"}',
                             content_type="application/json")
        with patch("requests.post", return_value=err):
            with pytest.raises(RuntimeError, match="401") as exc_info:
                _generate_gradium_tts("Hello", str(tmp_path / "test.wav"), {})
        assert "invalid api key" in str(exc_info.value)
        assert "secret-key-value" not in str(exc_info.value)

    def test_empty_audio_raises(self, tmp_path, monkeypatch):
        from speech.synthesis.providers import _generate_gradium_tts

        monkeypatch.setenv("GRADIUM_API_KEY", "test-key")
        with patch("requests.post", return_value=_fake_response(body=b"")):
            with pytest.raises(RuntimeError, match="empty audio"):
                _generate_gradium_tts("Hello", str(tmp_path / "test.wav"), {})


class TestGradiumDispatcher:
    def test_dispatcher_routes_to_gradium(self, tmp_path, monkeypatch):
        from tools.tts_tool import text_to_speech_tool

        monkeypatch.setenv("GRADIUM_API_KEY", "test-key")
        output_path = str(tmp_path / "out.wav")
        with patch("requests.post", return_value=_fake_response(body=b"audio")), \
             patch("tools.tts_tool._load_tts_config", return_value={"provider": "gradium"}):
            result = json.loads(text_to_speech_tool("Hello", output_path=output_path))

        assert result["success"] is True
        assert result["provider"] == "gradium"

    def test_requirements_true_with_key(self, monkeypatch):
        from tools.tts_tool import check_tts_requirements

        monkeypatch.setenv("GRADIUM_API_KEY", "test-key")
        with patch("tools.tts_tool._load_tts_config", return_value={"provider": "gradium"}), \
             patch("tools.tts_tool._import_edge_tts", side_effect=ImportError), \
             patch("tools.tts_tool._import_elevenlabs", side_effect=ImportError), \
             patch("tools.tts_tool._import_openai_client", side_effect=ImportError), \
             patch("tools.tts_tool._check_neutts_available", return_value=False):
            assert check_tts_requirements() is True

    def test_requirements_false_without_key(self):
        from tools.tts_tool import check_tts_requirements

        with patch("tools.tts_tool._load_tts_config", return_value={"provider": "gradium"}), \
             patch("tools.tts_tool._import_edge_tts", side_effect=ImportError), \
             patch("tools.tts_tool._import_elevenlabs", side_effect=ImportError), \
             patch("tools.tts_tool._import_openai_client", side_effect=ImportError), \
             patch("tools.tts_tool._check_neutts_available", return_value=False), \
             patch("tools.tts_tool._check_kittentts_available", return_value=False), \
             patch("tools.tts_tool._check_piper_available", return_value=False):
            assert check_tts_requirements() is False
