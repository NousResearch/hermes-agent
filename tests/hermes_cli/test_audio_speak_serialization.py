"""Serialization regression for ``/api/audio/speak`` synthesis.

Mobile live voice requests reply audio in parallel chunks. TTS provider accounts
can cap concurrent synthesis requests (ElevenLabs allows 2 on lower tiers);
when the extras arrive at once the provider rejects them with HTTP 429 and the
client loses that part of the reply. ``speak_text`` must serialize provider
synthesis so parallel requests queue instead of racing.
"""

import asyncio
import json
import threading

import pytest

from hermes_cli.web_models import TTSSpeakRequest
from hermes_cli.web_routers import audio


@pytest.mark.asyncio
async def test_speak_text_serializes_provider_synthesis(monkeypatch, tmp_path):
    active = 0
    peak = 0
    lock = threading.Lock()
    calls: list[str] = []
    # Without serialization all three worker threads meet here and overlap; with
    # serialization the first caller times out alone and the barrier breaks.
    barrier = threading.Barrier(3, timeout=0.25)

    def fake_tts(text: str) -> str:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            calls.append(text)
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        with lock:
            active -= 1
        path = tmp_path / f"{text}.mp3"
        path.write_bytes(b"mp3-bytes")
        return json.dumps({"success": True, "file_path": str(path), "provider": "fake"})

    async def run_scoped(_profile, fn):
        return await asyncio.to_thread(fn)

    monkeypatch.setattr(audio, "_run_config_scoped", run_scoped)
    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", fake_tts)

    results = await asyncio.gather(
        *(audio.speak_text(TTSSpeakRequest(text=f"chunk-{i}")) for i in range(3))
    )

    assert peak == 1, "provider synthesis calls overlapped"
    assert sorted(calls) == ["chunk-0", "chunk-1", "chunk-2"]
    assert all(result["ok"] for result in results)
    assert all(result["data_url"].startswith("data:audio/mpeg;base64,") for result in results)
