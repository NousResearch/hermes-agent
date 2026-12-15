"""A credentialed relay WebSocket dial never follows a redirect to plaintext ws:// off loopback.

websockets re-sends the upgrade headers, bearer included, on every redirect hop and only refuses
wss:// -> ws://. These tests run real websockets handshakes against local stand-in servers;
``relay.example`` is mapped to 127.0.0.1 at the event loop's connect, so the URL the client
sees stays non-loopback while nothing leaves the machine.
"""

from __future__ import annotations

import asyncio

import pytest

from gateway.relay.ws_transport import WEBSOCKETS_AVAILABLE, WebSocketRelayTransport

pytestmark = pytest.mark.skipif(not WEBSOCKETS_AVAILABLE, reason="websockets not installed")


async def _server(reply: bytes):
    seen: list[bytes] = []

    async def handle(reader, writer):
        seen.append(await reader.read(65536))
        writer.write(reply)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1], seen


def _redirect_to(location: str) -> bytes:
    return f"HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\n\r\n".encode()


_BAD_GATEWAY = b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n"


@pytest.fixture(autouse=True)
def _no_env_proxy(monkeypatch):
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(k, raising=False)


async def _dial_through_redirect(monkeypatch, target_host: str) -> tuple[list[bytes], str]:
    second, second_port, second_seen = await _server(_BAD_GATEWAY)
    first, first_port, _ = await _server(_redirect_to(f"ws://{target_host}:{second_port}/relay"))
    loop = asyncio.get_running_loop()
    real_connect = loop.create_connection

    async def connect(factory, host=None, port=None, **kwargs):
        if host == "relay.example":
            host = "127.0.0.1"
        return await real_connect(factory, host, port, **kwargs)

    monkeypatch.setattr(loop, "create_connection", connect)
    t = WebSocketRelayTransport(f"ws://127.0.0.1:{first_port}/relay", "discord", "bot1",
                                gateway_id="gw-sentinel", upgrade_secret="sentinel-secret")
    try:
        with pytest.raises(Exception) as caught:
            await asyncio.wait_for(t.connect(), 10)
    finally:
        first.close()
        second.close()
    return second_seen, str(caught.value)


@pytest.mark.asyncio
async def test_credentialed_dial_refuses_a_redirect_to_plaintext_remote(monkeypatch):
    seen, error = await _dial_through_redirect(monkeypatch, "relay.example")

    assert not any(b"Authorization" in request for request in seen)
    assert "ws://relay.example refused" in error


@pytest.mark.asyncio
async def test_credentialed_dial_follows_a_redirect_that_stays_on_loopback(monkeypatch):
    seen, error = await _dial_through_redirect(monkeypatch, "127.0.0.1")

    assert len(seen) == 1 and b"Authorization: Bearer " in seen[0]
    assert "502" in error


@pytest.mark.asyncio
async def test_loopback_redirect_to_wss_uses_configured_proxy(monkeypatch):
    first, port, _ = await _server(_redirect_to("wss://relay.example/relay"))
    monkeypatch.setenv("wss_proxy", "http://proxy.example:8123")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    loop = asyncio.get_running_loop()
    real_connect = loop.create_connection
    routed = []

    async def connect(factory, host=None, port=None, **kwargs):
        if host == "127.0.0.1":
            return await real_connect(factory, host, port, **kwargs)
        routed.append((host, port))
        raise OSError("route recorded")

    monkeypatch.setattr(loop, "create_connection", connect)
    transport = WebSocketRelayTransport(f"ws://127.0.0.1:{port}/relay", "discord", "bot1",
                                        gateway_id="gw-sentinel", upgrade_secret="sentinel-secret")
    async with first:
        with pytest.raises(OSError, match="route recorded"):
            await transport.connect()
    assert routed == [("proxy.example", 8123)]
