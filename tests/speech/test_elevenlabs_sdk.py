"""Exercise ElevenLabs HTTP synthesis with the real SDK and an in-memory transport."""

from __future__ import annotations

import json
from contextlib import contextmanager
from functools import partial

import httpx
import pytest

ElevenLabs = pytest.importorskip("elevenlabs.client", reason="elevenlabs (tts-premium extra) required").ElevenLabs

from speech.synthesis import streaming as tts_streaming
from tools import tts_tool
from tools.registry import registry

_AUDIO = b"ID3\x03\x00\x00\x00\x00\x00\x00"


@contextmanager
def _wired_sdk(monkeypatch, config: dict, handler):
    with httpx.Client(transport=httpx.MockTransport(handler)) as transport:
        monkeypatch.setattr(tts_tool, "_import_elevenlabs", lambda: partial(ElevenLabs, httpx_client=transport))
        monkeypatch.setattr(tts_tool, "_resolve_provider_key", lambda *_args: "test-key")
        monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: config)
        yield


def _synthesize_sync(tmp_path) -> dict:
    entry = registry.get_entry("text_to_speech")
    assert entry is not None
    return json.loads(entry.handler({"text": "Hello.", "output_path": str(tmp_path / "speech.mp3")}))


def _resolve_streamer(config: dict) -> tts_streaming.StreamingTTSProvider:
    provider = tts_streaming.resolve_streaming_provider(config)
    assert provider is not None
    return provider


@pytest.mark.parametrize("base_url", [None, "   ", "http://127.0.0.1:9876/proxy/"])
@pytest.mark.parametrize("streaming", [False, True])
def test_elevenlabs_synthesis_uses_configured_endpoint(tmp_path, monkeypatch, base_url, streaming):
    """Both synthesis paths preserve custom URL schemes, ports and path prefixes, and default on blank URLs."""
    seen: list[tuple[str, str | None]] = []
    config = {"provider": "elevenlabs", "elevenlabs": {"voice_id": "test-voice", "base_url": base_url}}

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url.copy_with(query=None)), request.headers.get("xi-api-key")))
        return httpx.Response(200, content=_AUDIO)

    with _wired_sdk(monkeypatch, config, respond):
        if streaming:
            result = b"".join(_resolve_streamer(config).stream("Hello."))
        else:
            response = _synthesize_sync(tmp_path)
            assert response["success"], response
            result = (tmp_path / "speech.mp3").read_bytes()

    assert result == _AUDIO
    expected_base = ((base_url or "").strip() or "https://api.elevenlabs.io").rstrip("/")
    assert seen == [(f"{expected_base}/v1/text-to-speech/test-voice", "test-key")]


@pytest.mark.parametrize("streaming", [False, True])
def test_elevenlabs_sdk_error_surfaces_vendor_message(tmp_path, monkeypatch, streaming):
    """Real SDK 2 ApiError responses surface as the vendor's error sentence on both synthesis paths."""
    config = {"provider": "elevenlabs", "elevenlabs": {"voice_id": "test-voice"}}
    expected = "ElevenLabs TTS error (HTTP 401): Invalid API key"

    def reject(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"detail": {"type": "authentication_error", "code": "unauthorized",
                             "message": "Invalid API key", "status": "invalid_api_key"}},
        )

    with _wired_sdk(monkeypatch, config, reject):
        if streaming:
            with pytest.raises(RuntimeError) as err:
                list(_resolve_streamer(config).stream("Hello."))
            assert str(err.value) == expected
        else:
            response = _synthesize_sync(tmp_path)
            assert not response["success"]
            assert response["error"].endswith(expected)
            assert "status_code:" not in response["error"]
