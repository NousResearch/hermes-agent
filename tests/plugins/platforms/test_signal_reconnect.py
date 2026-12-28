"""Signal must only dispatch event streams and back off across short-lived subscriptions."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from gateway.config import PlatformConfig
from gateway.platform_registry import platform_registry
from hermes_cli.plugins import discover_plugins
from plugins.platforms.signal import adapter as signal


async def _listen(monkeypatch, responses):
    discover_plugins()
    config = PlatformConfig(enabled=True, extra={"http_url": "http://127.0.0.1:1", "account": "fixture"})
    adapter = platform_registry.get("signal").adapter_factory(config)
    adapter._handle_envelope = AsyncMock()
    adapter._running = True
    delays = []

    async def pause(delay):
        delays.append(delay)
        if len(delays) == len(responses):
            adapter._running = False

    monkeypatch.setattr(signal, "asyncio", SimpleNamespace(sleep=pause, CancelledError=asyncio.CancelledError))
    monkeypatch.setattr(signal, "random", SimpleNamespace(random=lambda: 0.0))
    transport = httpx.MockTransport(lambda request: responses[len(delays)])
    async with httpx.AsyncClient(transport=transport) as adapter.client:
        await adapter._sse_listener()
    return adapter, delays


@pytest.mark.asyncio
@pytest.mark.parametrize("status, media_type", [
    (400, "text/event-stream"), (503, "text/event-stream"), (201, "text/event-stream"),
    (200, "application/json"), (200, "text/event-stream-extra"), (200, None),
])
async def test_only_event_streams_dispatch_envelopes(monkeypatch, status, media_type):
    bad = httpx.Response(status, headers={"Content-Type": media_type} if media_type else {},
                         content=b'data: {"id": "rejected"}\n\n')
    good = httpx.Response(200, headers={"Content-Type": "Text/Event-Stream; charset=utf-8"},
                          content=b'data: {"id": "accepted"}\n\n')
    adapter, _ = await _listen(monkeypatch, [bad, good])
    adapter._handle_envelope.assert_awaited_once_with({"id": "accepted"})


@pytest.mark.asyncio
@pytest.mark.parametrize("read_error", [False, True])
async def test_backoff_survives_short_streams_until_a_stable_subscription(monkeypatch, read_error):
    now = 0.0
    monkeypatch.setattr(signal, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))

    class Stream(httpx.AsyncByteStream):
        def __init__(self, seconds):
            self.seconds = seconds

        async def __aiter__(self):
            nonlocal now
            yield b": keepalive\n\n"
            now += self.seconds
            if read_error:
                raise httpx.ReadError("stream closed")

    headers = {"Content-Type": "text/event-stream"}
    responses = [
        httpx.Response(503),
        httpx.Response(200, headers=headers, content=b""),
        httpx.Response(200, headers=headers, stream=Stream(1)),
        httpx.Response(200, headers=headers, stream=Stream(30)),
        httpx.Response(503),
    ]
    _, delays = await _listen(monkeypatch, responses)
    assert delays == [2, 4, 8, 2, 4]
