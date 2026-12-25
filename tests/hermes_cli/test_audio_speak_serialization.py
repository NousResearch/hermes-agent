"""Serialization regression for ``/api/audio/speak`` synthesis.

Mobile live voice requests reply audio in parallel chunks. TTS provider accounts
can cap concurrent synthesis requests (ElevenLabs allows 2 on lower tiers);
when the extras arrive at once the provider rejects them with HTTP 429 and the
client loses that part of the reply. ``speak_text`` must serialize provider
synthesis so parallel requests queue instead of racing, without letting one
provider stall another.
"""

import asyncio
import contextvars
import json
import threading

import pytest

from hermes_cli.web_models import TTSSpeakRequest
from hermes_cli.web_routers import audio


def _write_audio(tmp_path, text: str, provider: str = "fake") -> str:
    path = tmp_path / f"{provider}-{text}.mp3"
    path.write_bytes(b"mp3-bytes")
    return json.dumps({"success": True, "file_path": str(path), "provider": provider})


async def _run_scoped(_profile, fn):
    return await asyncio.to_thread(fn)


def _install_elevenlabs_config(monkeypatch):
    monkeypatch.setattr("tools.tts_tool._load_tts_config", lambda: {"provider": "elevenlabs"})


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
        return _write_audio(tmp_path, text)

    monkeypatch.setattr(audio, "_run_config_scoped", _run_scoped)
    _install_elevenlabs_config(monkeypatch)
    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", fake_tts)

    results = await asyncio.gather(
        *(audio.speak_text(TTSSpeakRequest(text=f"chunk-{i}")) for i in range(3))
    )

    assert peak == 1, "provider synthesis calls overlapped"
    assert sorted(calls) == ["chunk-0", "chunk-1", "chunk-2"]
    assert all(result["ok"] for result in results)
    assert all(result["data_url"].startswith("data:audio/mpeg;base64,") for result in results)


def test_speak_text_serialization_survives_a_second_event_loop(monkeypatch, tmp_path):
    """An asyncio.Semaphore is bound to the loop that first waits on it; a second
    loop in the same process (TestClient contexts, a reloaded worker) must not 500."""
    monkeypatch.setattr(audio, "_run_config_scoped", _run_scoped)
    _install_elevenlabs_config(monkeypatch)

    def run_batch():
        state = {"active": 0, "peak": 0}
        lock = threading.Lock()
        barrier = threading.Barrier(3, timeout=0.25)

        def fake_tts(text: str) -> str:
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass
            with lock:
                state["active"] -= 1
            return _write_audio(tmp_path, text)

        monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", fake_tts)

        async def batch():
            return await asyncio.gather(
                *(audio.speak_text(TTSSpeakRequest(text=f"chunk-{i}")) for i in range(3))
            )

        return asyncio.run(batch()), state["peak"]

    for _ in range(2):
        results, peak = run_batch()
        assert all(result["ok"] for result in results)
        assert peak == 1


@pytest.mark.asyncio
async def test_speak_text_does_not_block_other_providers(monkeypatch, tmp_path):
    provider_var: contextvars.ContextVar[str] = contextvars.ContextVar("tts_provider")
    slow_started = threading.Event()
    release_slow = threading.Event()

    def fake_tts(text: str) -> str:
        provider = provider_var.get()
        if text == "slow":
            slow_started.set()
            release_slow.wait(timeout=5)
        return _write_audio(tmp_path, text, provider)

    monkeypatch.setattr(audio, "_run_config_scoped", _run_scoped)
    monkeypatch.setattr(
        "tools.tts_tool._load_tts_config", lambda: {"provider": provider_var.get()}
    )
    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", fake_tts)

    async def call(text: str, provider: str):
        provider_var.set(provider)
        return await audio.speak_text(TTSSpeakRequest(text=text))

    slow_task = asyncio.create_task(call("slow", "elevenlabs"))
    try:
        assert await asyncio.to_thread(slow_started.wait, 5)
        fast = await asyncio.wait_for(call("fast", "edge"), timeout=2)
        assert fast["ok"]
    finally:
        release_slow.set()
    assert (await slow_task)["ok"]
