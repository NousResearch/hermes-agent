"""SimpleX WebSocket lifecycle against a real loopback server."""
import asyncio
import json

import pytest

from gateway.config import PlatformConfig
from tests.gateway._plugin_adapter_loader import load_plugin_adapter

websockets = pytest.importorskip("websockets")
_simplex = load_plugin_adapter("simplex")


def _adapter(port):
    return _simplex.SimplexAdapter(PlatformConfig(enabled=True, extra={"ws_url": f"ws://127.0.0.1:{port}"}))


@pytest.mark.asyncio
async def test_connect_returns_only_once_sends_reach_the_daemon():
    got = asyncio.Queue()

    async def daemon(ws):
        async for raw in ws:
            got.put_nowait(json.loads(raw)["cmd"])

    async with websockets.serve(daemon, "127.0.0.1", 0) as srv:
        adapter = _adapter(srv.sockets[0].getsockname()[1])
        assert await adapter.connect() is True
        await adapter.send("4", "boot notice")
        assert "boot notice" in await asyncio.wait_for(got.get(), 5)
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_connect_fails_when_listener_never_opens(monkeypatch):
    monkeypatch.setattr(_simplex, "WS_READY_TIMEOUT", 0.3)
    seen = 0

    def only_probe(conn, request):
        nonlocal seen
        seen += 1
        return None if seen == 1 else conn.respond(503, "busy")

    async def daemon(ws):
        await ws.wait_closed()

    async with websockets.serve(daemon, "127.0.0.1", 0, process_request=only_probe) as srv:
        adapter = _adapter(srv.sockets[0].getsockname()[1])
        assert await adapter.connect() is False
        assert not adapter.is_connected
        assert adapter._ws_task.done() and adapter._health_task.done()


@pytest.mark.asyncio
@pytest.mark.parametrize("drop", ["daemon", "shutdown"])
async def test_in_flight_command_ends_when_socket_closes(drop):
    received = asyncio.Event()

    async def daemon(ws):
        async for _ in ws:
            received.set()
            if drop == "daemon":
                await ws.close()

    async with websockets.serve(daemon, "127.0.0.1", 0) as srv:
        adapter = _adapter(srv.sockets[0].getsockname()[1])
        await adapter.connect()
        assert adapter._ws is not None
        command = asyncio.create_task(adapter._send_command("/contacts", timeout=30))
        await asyncio.wait_for(received.wait(), 5)
        if drop == "shutdown":
            await adapter.disconnect()
        assert await asyncio.wait_for(command, 5) is None
        assert not adapter._pending_responses
        await adapter.disconnect()
