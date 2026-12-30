"""Edge TTS asks edge-tts for a wider drop-retry window than its 2-attempt default."""

from __future__ import annotations

import asyncio
from pathlib import Path

from speech.synthesis import providers


def test_edge_tts_widens_the_drop_retry_window(monkeypatch, tmp_path):
    seen: dict = {}

    class _Communicate:
        def __init__(self, text, **kwargs):
            seen.update(kwargs)

        async def save(self, path):
            Path(path).write_bytes(b"ID3audio")

    fake = type("FakeEdge", (), {"Communicate": _Communicate})
    monkeypatch.setattr("tools.tts_tool._import_edge_tts", lambda: fake)
    out = tmp_path / "out.mp3"

    result = asyncio.run(providers._generate_edge_tts("Hello there.", str(out), {}))

    assert result == str(out) and out.read_bytes() == b"ID3audio"
    # edge-tts's default (2 retries, 1s + 2s apart) is shorter than a typical drop window on the
    # free endpoint, so one sentence of a long reply dies.
    assert seen["max_retries"] > 2
