"""An accepted Signal send must not be replayed after its acknowledgement is lost."""

from unittest.mock import AsyncMock

import httpx
import pytest
from aiohttp import web

from gateway.config import PlatformConfig
from gateway.platform_registry import platform_registry
from hermes_cli.plugins import discover_plugins
from plugins.platforms.signal import signal_rate_limit


@pytest.fixture(autouse=True)
def reset_scheduler():
    signal_rate_limit._reset_scheduler()
    yield
    signal_rate_limit._reset_scheduler()


async def _send(channel, url, image=None, text="once"):
    config = PlatformConfig(enabled=True, extra={"http_url": url, "account": "fixture"})
    discover_plugins()
    signal = platform_registry.get("signal")
    if channel == "standalone":
        return await signal.standalone_sender_fn(config, "group:fixture", text)
    adapter = signal.adapter_factory(config)
    adapter._stop_typing_indicator = AsyncMock()
    async with httpx.AsyncClient() as adapter.client:
        if channel == "images":
            result = await adapter.send_multiple_images("group:fixture", [(f"file://{image}", "")])
        else:
            result = await adapter._send_with_retry("group:fixture", text)
    return {"success": result.success, "error": result.error, **(result.raw_response or {})}


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["text", "images", "standalone"])
@pytest.mark.parametrize("reply", ["lost", "malformed", "missing", "mixed", "mixed_error"])
async def test_uncertain_signal_delivery_is_not_replayed(tmp_path, channel, reply):
    accepted = []

    async def accept(request):
        payload = await request.json()
        accepted.append(payload["method"])
        if reply == "lost":
            request.transport.close()
        if reply in ("lost", "malformed"):
            return web.Response(body=b"{")
        if reply == "missing":
            return web.json_response({"id": payload["id"]})
        result = {"timestamp": 123, "results": [{"type": "SUCCESS"}, {"type": "RATE_LIMIT_FAILURE"}]}
        if reply == "mixed_error":
            error = {"code": -5, "message": "Rate limit", "data": {"response": result}}
            return web.json_response({"id": payload["id"], "error": error})
        return web.json_response({"id": payload["id"], "result": result})

    app = web.Application()
    app.router.add_post("/api/v1/rpc", accept)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        image = tmp_path / "example.png"
        image.write_bytes(b"fixture")
        outcome = await _send(channel, f"http://127.0.0.1:{runner.addresses[0][1]}", image)
    finally:
        await runner.cleanup()

    assert accepted == ["send"]
    assert not outcome.get("success")
    assert "unconfirmed" in outcome["error"].lower()
    if channel != "standalone":
        assert outcome["delivery_uncertain"] and outcome["partial_overflow"]


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["text", "standalone"])
@pytest.mark.parametrize("setup_error", [
    httpx.ConnectError, httpx.ProxyError, httpx.UnsupportedProtocol, pytest.param(None, id="rate_limit"),
])
async def test_can_retry_before_acceptance(monkeypatch, channel, setup_error):
    attempts = []

    async def post(client, url, *, json, **kwargs):
        attempts.append(json["method"])
        request = httpx.Request("POST", url)
        if len(attempts) == 1:
            if setup_error is not None:
                raise setup_error("not connected", request=request)
            return httpx.Response(200, request=request, json={"error": {"code": -5, "message": "Rate limit"}})
        return httpx.Response(200, request=request, json={"result": {"timestamp": 123}})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    result = await _send(channel, "http://127.0.0.1:1")
    assert attempts == ["send", "send"]
    assert result["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [httpx.ProxyError, httpx.ReadError])
async def test_failure_on_second_chunk_does_not_replay_the_first(monkeypatch, failure):
    attempts = []

    async def post(client, url, *, json, **kwargs):
        attempts.append(json["params"]["message"])
        request = httpx.Request("POST", url)
        if len(attempts) == 2:
            raise failure("connection failed", request=request)
        return httpx.Response(200, request=request, json={"result": {"timestamp": 123}})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    result = await _send("text", "http://127.0.0.1:1", text="word " * 1800)
    assert len(attempts) == 2
    assert not result["success"]
    assert result["partial_overflow"]
    assert (result["delivered_chunks"], result["total_chunks"]) == (1, 2)
    assert result.get("delivery_uncertain", False) is (failure is httpx.ReadError)
