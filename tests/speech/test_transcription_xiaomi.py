"""Xiaomi MiMo ASR STT provider: credential gating, aliases, wire shape, transcoding, and setup."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def test_get_provider_gating_and_aliases(monkeypatch):
    """Explicit ``provider: xiaomi`` (or aliases ``mimo`` / ``xiaomi-mimo``) requires
    ``XIAOMI_API_KEY`` or ``MIMO_API_KEY``."""
    monkeypatch.delenv("XIAOMI_API_KEY", raising=False)
    monkeypatch.delenv("MIMO_API_KEY", raising=False)
    from speech.transcription.transcriber import _get_provider

    assert _get_provider({"provider": "xiaomi"}) == "none"
    assert _get_provider({"provider": "mimo"}) == "none"
    assert _get_provider({"provider": "xiaomi-mimo"}) == "none"

    monkeypatch.setenv("MIMO_API_KEY", "mimo-key")
    assert _get_provider({"provider": "xiaomi"}) == "xiaomi"
    assert _get_provider({"provider": "mimo"}) == "xiaomi"
    assert _get_provider({"provider": "xiaomi-mimo"}) == "xiaomi"

    monkeypatch.delenv("MIMO_API_KEY", raising=False)
    monkeypatch.setenv("XIAOMI_API_KEY", "xiaomi-key")
    assert _get_provider({"provider": "xiaomi"}) == "xiaomi"


def test_transcribe_wav_posts_inline_audio_and_reads_content(monkeypatch, tmp_path):
    """Direct WAV sends POST /chat/completions with Bearer auth, data URL, format=wav, and language."""
    monkeypatch.setenv("XIAOMI_API_KEY", "xm-test-key")
    monkeypatch.delenv("XIAOMI_STT_BASE_URL", raising=False)
    monkeypatch.delenv("XIAOMI_BASE_URL", raising=False)
    monkeypatch.delenv("MIMO_BASE_URL", raising=False)
    audio = tmp_path / "sample.wav"
    raw = b"RIFF\x24\x00\x00\x00WAVEfmt "
    audio.write_bytes(raw)
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "choices": [{"message": {"content": " 你好，世界！ "}}],
    }
    stt_config = {"language": "zh", "xiaomi": {"model": "mimo-v2.5-asr"}}
    with patch("requests.post", return_value=response) as post, \
         patch("speech.transcription.transcriber._load_stt_config", return_value=stt_config):
        from speech.transcription.transcriber import _dispatch_stt_provider
        result = _dispatch_stt_provider(str(audio), "xiaomi", stt_config)

    assert result == {"success": True, "transcript": "你好，世界！", "provider": "xiaomi"}
    url, kwargs = post.call_args.args[0], post.call_args.kwargs
    assert url == "https://api.xiaomimimo.com/v1/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer xm-test-key"
    body = json.loads(kwargs["data"])
    assert body["model"] == "mimo-v2.5-asr"
    assert body["asr_options"] == {"language": "zh"}
    part = body["messages"][0]["content"][0]
    assert part["type"] == "input_audio"
    assert part["input_audio"]["format"] == "wav"
    expected_b64 = base64.b64encode(raw).decode("ascii")
    assert part["input_audio"]["data"] == f"data:audio/wav;base64,{expected_b64}"


def test_transcribe_mp3_honors_custom_base_url_and_auto_language(monkeypatch, tmp_path):
    """Custom ``stt.xiaomi.base_url`` (e.g. Token Plan cluster) overrides default endpoint."""
    monkeypatch.setenv("MIMO_API_KEY", "tp-test-key")
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"ID3\x03\x00\x00")
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "choices": [{"message": {"content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]}}],
    }
    stt_config = {
        "language": "",
        "xiaomi": {"base_url": "https://token-plan-cn.xiaomimimo.com/v1/"},
    }
    with patch("requests.post", return_value=response) as post, \
         patch("speech.transcription.transcriber._load_stt_config", return_value=stt_config):
        from speech.transcription.transcriber import _dispatch_stt_provider
        result = _dispatch_stt_provider(str(audio), "xiaomi", stt_config)

    assert result == {"success": True, "transcript": "hello world", "provider": "xiaomi"}
    assert post.call_args.args[0] == "https://token-plan-cn.xiaomimimo.com/v1/chat/completions"
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer tp-test-key"
    body = json.loads(post.call_args.kwargs["data"])
    assert body["asr_options"] == {"language": "auto"}
    assert body["messages"][0]["content"][0]["input_audio"]["format"] == "mp3"
    assert body["messages"][0]["content"][0]["input_audio"]["data"].startswith("data:audio/mpeg;base64,")


def test_non_wav_mp3_transcodes_via_ffmpeg(monkeypatch, tmp_path):
    """Telegram .ogg / trimmed .m4a inputs are transcoded via ffmpeg to MP3 before upload."""
    monkeypatch.setenv("XIAOMI_API_KEY", "xm-test-key")
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"OggS" + b"\x00" * 16)
    mp3_bytes = b"ID3fake-mp3"

    def fake_run_quiet(cmd, **_kwargs):
        out_path = Path(cmd[-1])
        out_path.write_bytes(mp3_bytes)
        return MagicMock(returncode=0, stdout="", stderr="")

    response = MagicMock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": "transcoded ok"}}]}
    stt_config = {"xiaomi": {}}
    with patch("speech.transcription.cloud._find_ffmpeg_binary", return_value="/usr/bin/ffmpeg"), \
         patch("speech.transcription.cloud._run_quiet", side_effect=fake_run_quiet) as run_quiet, \
         patch("requests.post", return_value=response) as post, \
         patch("speech.transcription.transcriber._load_stt_config", return_value=stt_config):
        from speech.transcription.transcriber import _dispatch_stt_provider
        result = _dispatch_stt_provider(str(audio), "xiaomi", stt_config)

    assert result == {"success": True, "transcript": "transcoded ok", "provider": "xiaomi"}
    assert run_quiet.call_count == 1
    assert "libmp3lame" in run_quiet.call_args.args[0]
    body = json.loads(post.call_args.kwargs["data"])
    part = body["messages"][0]["content"][0]["input_audio"]
    assert part["format"] == "mp3"
    assert part["data"] == f"data:audio/mpeg;base64,{base64.b64encode(mp3_bytes).decode('ascii')}"


def test_non_wav_mp3_falls_back_to_wav_when_libmp3lame_fails(monkeypatch, tmp_path):
    """When libmp3lame fails in a minimal ffmpeg build, _prepare_xiaomi_audio falls back to PCM WAV."""
    monkeypatch.setenv("XIAOMI_API_KEY", "xm-test-key")
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"OggS" + b"\x00" * 16)
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "

    def fake_run_quiet(cmd, **_kwargs):
        if "libmp3lame" in cmd:
            raise subprocess.CalledProcessError(1, cmd, stderr="Unknown encoder 'libmp3lame'")
        Path(cmd[-1]).write_bytes(wav_bytes)
        return MagicMock(returncode=0, stdout="", stderr="")

    response = MagicMock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": "wav fallback ok"}}]}
    stt_config = {"xiaomi": {}}
    with patch("speech.transcription.cloud._find_ffmpeg_binary", return_value="/usr/bin/ffmpeg"), \
         patch("speech.transcription.cloud._run_quiet", side_effect=fake_run_quiet) as run_quiet, \
         patch("requests.post", return_value=response) as post, \
         patch("speech.transcription.transcriber._load_stt_config", return_value=stt_config):
        from speech.transcription.transcriber import _dispatch_stt_provider
        result = _dispatch_stt_provider(str(audio), "xiaomi", stt_config)

    assert result == {"success": True, "transcript": "wav fallback ok", "provider": "xiaomi"}
    assert run_quiet.call_count == 2
    assert "pcm_s16le" in run_quiet.call_args_list[1].args[0]
    part = json.loads(post.call_args.kwargs["data"])["messages"][0]["content"][0]["input_audio"]
    assert part["format"] == "wav"
    assert part["data"] == f"data:audio/wav;base64,{base64.b64encode(wav_bytes).decode('ascii')}"


def test_non_wav_mp3_without_ffmpeg_returns_clear_error(monkeypatch, tmp_path):
    monkeypatch.setenv("XIAOMI_API_KEY", "xm-test-key")
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"OggS" + b"\x00" * 16)
    stt_config = {"xiaomi": {}}
    with patch("speech.transcription.cloud._find_ffmpeg_binary", return_value=None), \
         patch("speech.transcription.transcriber._load_stt_config", return_value=stt_config):
        from speech.transcription.transcriber import _dispatch_stt_provider
        result = _dispatch_stt_provider(str(audio), "xiaomi", stt_config)

    assert result["success"] is False
    assert "ffmpeg" in result["error"].lower()
    assert ".ogg" in result["error"]


@pytest.mark.parametrize("status_code,payload,expected_msg", [
    (401, {"error": {"message": "Invalid API Key"}}, "HTTP 401"),
    (400, {"error": {"message": "Invalid audio"}}, "Invalid audio"),
])
def test_http_errors_surface_provider_detail(monkeypatch, tmp_path, status_code, payload, expected_msg):
    monkeypatch.setenv("XIAOMI_API_KEY", "bad-key")
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    response = MagicMock(status_code=status_code)
    response.json.return_value = payload
    response.text = json.dumps(payload)
    stt_config = {"xiaomi": {}}
    with patch("requests.post", return_value=response), \
         patch("speech.transcription.transcriber._load_stt_config", return_value=stt_config):
        from speech.transcription.transcriber import _dispatch_stt_provider
        result = _dispatch_stt_provider(str(audio), "xiaomi", stt_config)

    assert result["success"] is False
    assert "Xiaomi MiMo" in result["error"]
    assert expected_msg in result["error"]


def test_empty_transcript_returns_no_speech(monkeypatch, tmp_path):
    monkeypatch.setenv("XIAOMI_API_KEY", "xm-test-key")
    audio = tmp_path / "silence.wav"
    audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    response = MagicMock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": "   "}}]}
    stt_config = {"xiaomi": {}}
    with patch("requests.post", return_value=response), \
         patch("speech.transcription.transcriber._load_stt_config", return_value=stt_config):
        from speech.transcription.transcriber import _dispatch_stt_provider
        result = _dispatch_stt_provider(str(audio), "xiaomi", stt_config)

    assert result["success"] is False
    assert result.get("no_speech") is True


def test_upload_limit_stays_below_10mb_after_base64():
    from speech.transcription.chunking import upload_limit

    max_bytes, max_seconds = upload_limit("xiaomi", "mimo-v2.5-asr")
    assert max_bytes == 7 * 1024 * 1024
    assert max_seconds is None
    assert ((max_bytes + 2) // 3) * 4 < 10 * 1024 * 1024
