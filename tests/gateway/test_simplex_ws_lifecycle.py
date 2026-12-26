"""SimpleX WebSocket lifecycle against a real loopback server."""
import asyncio
import json
import time

import pytest

from gateway.config import PlatformConfig
from tests.gateway._plugin_adapter_loader import load_plugin_adapter

websockets = pytest.importorskip("websockets")
_simplex = load_plugin_adapter("simplex")


def _adapter(port):
    return _simplex.SimplexAdapter(PlatformConfig(enabled=True, extra={"ws_url": f"ws://127.0.0.1:{port}"}))


@pytest.mark.asyncio
async def test_connect_opens_single_socket_and_receives_queued_events():
    connections = 0
    got = asyncio.Queue()
    events: list[dict] = []
    received_all = asyncio.Event()

    async def daemon(ws):
        nonlocal connections
        connections += 1
        for i in range(3):
            await ws.send(json.dumps({"resp": {"type": "newChatItems", "chatItems": [{"id": i}]}}))
        async for raw in ws:
            got.put_nowait(json.loads(raw)["cmd"])

    async with websockets.serve(daemon, "127.0.0.1", 0) as srv:
        adapter = _adapter(srv.sockets[0].getsockname()[1])
        orig = adapter._handle_event

        async def record(event):
            events.append(event)
            if len([e for e in events if (e.get("resp") or {}).get("type") == "newChatItems"]) >= 3:
                received_all.set()
            await orig(event)

        adapter._handle_event = record
        assert await adapter.connect() is True
        await adapter.send("4", "boot notice")
        assert "boot notice" in await asyncio.wait_for(got.get(), 5)
        await asyncio.wait_for(received_all.wait(), 5)
        assert connections == 1
        assert len([e for e in events if (e.get("resp") or {}).get("type") == "newChatItems"]) == 3
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_connect_fails_fast_when_listener_is_rejected():
    def reject(conn, request):
        return conn.respond(503, "busy")

    async def daemon(ws):
        await ws.wait_closed()

    async with websockets.serve(daemon, "127.0.0.1", 0, process_request=reject) as srv:
        adapter = _adapter(srv.sockets[0].getsockname()[1])
        started = time.monotonic()
        assert await adapter.connect() is False
        elapsed = time.monotonic() - started
        assert elapsed < 3.0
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
