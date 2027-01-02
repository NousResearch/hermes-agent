"""An upgrade whose request line names the whole URL reaches the same route as one naming the path (#181153)."""
import asyncio
import contextlib
from types import SimpleNamespace

import pytest

from hermes_cli import web_server
from hermes_cli.web_server_lifecycle import build_listener_server
from tests.waiting import async_wait_until


def _listener(kind, app, monkeypatch):
    if kind == "gateway":
        return build_listener_server(app, "127.0.0.1", 0, auth_required=True, lifespan="off")[1]
    monkeypatch.setattr(web_server, "app", app)
    return web_server._build_uvicorn_server("127.0.0.1", 0)[1]


async def _seen_scopes(server, seen, targets):
    """What the app is given for each raw request *target*; a stock client only sends the path form."""
    task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(30):
            await async_wait_until(lambda: server.started)
            host, port = server.servers[0].sockets[0].getsockname()[:2]
            for target in targets:
                reader, writer = await asyncio.open_connection(host, port)
                writer.write((f"GET {target} HTTP/1.1\r\nHost: 192.168.1.15:9120\r\nUpgrade: websocket\r\n"
                              "Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
                              "Sec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAA==\r\n\r\n").encode())
                await reader.read()  # the app refuses every socket, so the server ends the connection
                writer.close()
    finally:
        server.should_exit = True
        with contextlib.suppress(asyncio.CancelledError):
            await task
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["gateway", "dashboard"])
async def test_an_absolute_request_target_is_routed_by_its_path(kind, monkeypatch):
    seen = []

    async def app(scope, receive, send):
        if scope["type"] == "websocket":
            host = dict(scope["headers"])[b"host"]
            seen.append((scope["path"], scope["raw_path"], scope["query_string"], host))
            await send({"type": "websocket.close", "code": 4401})

    app.state = SimpleNamespace(auth_required=True)
    authority = "192.168.1.15:9120"
    path = "/api/ws%20x?ticket=a&next=ws://other/y"
    targets = [path, f"ws://{authority}{path}", f"WSS://{authority}{path}", f"http://{authority}{path}"]
    await _seen_scopes(_listener(kind, app, monkeypatch), seen, [*targets, f"ws://{authority}", f"ws://{authority}?a=1"])

    same = ("/api/ws x", b"/api/ws%20x", b"ticket=a&next=ws://other/y", authority.encode())
    assert seen[:4] == [same] * 4
    assert [row[0:3:2] for row in seen[4:]] == [("/", b""), ("/", b"a=1")]
