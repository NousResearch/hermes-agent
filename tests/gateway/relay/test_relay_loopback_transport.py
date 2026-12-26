"""Relay credentials over plaintext loopback reach the local connector itself.

A ``ws://``/``http://`` relay URL is accepted only for loopback, and only because nothing leaves
the machine. An HTTP proxy from the environment or an installed urllib opener would break that:
the bearer would travel in clear text to the proxy. Everything here runs against local
stand-in servers.
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.request
from collections.abc import Callable

import pytest

from gateway import relay
from gateway.relay.media import RelayMediaClient, media_base_url
from gateway.relay.ws_transport import WEBSOCKETS_AVAILABLE, WebSocketRelayTransport


async def _capture_server(reply: bytes | Callable[[], bytes]):
    """A local TCP server that records each request's bytes (answering CONNECT like a proxy).
    ``reply`` may be a callable, read per request, for a reply that names the server's port."""
    seen: list[bytes] = []

    async def handle(reader, writer):
        data = await reader.read(65536)
        seen.append(data)
        if data.startswith(b"CONNECT"):
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await writer.drain()
            seen.append(await reader.read(65536))
        writer.write(reply() if callable(reply) else reply)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1], seen


_OK_JSON = b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}'
_BAD_GATEWAY = b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n"


@pytest.fixture(autouse=True)
def _no_env_proxy(monkeypatch):
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(k, raising=False)


@pytest.mark.asyncio
async def test_connector_post_to_loopback_plaintext_skips_the_installed_proxy(monkeypatch):
    proxy, proxy_port, via_proxy = await _capture_server(_BAD_GATEWAY)
    connector, connector_port, direct = await _capture_server(_OK_JSON)
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)  # no OS proxy-exception lists
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{proxy_port}"})))
    try:
        def post():
            with relay._json_post(f"http://127.0.0.1:{connector_port}/relay/policy", "sentinel-bearer", {}, 5) as resp:
                return json.loads(resp.read())

        assert await asyncio.to_thread(post) == {}
    finally:
        proxy.close()
        connector.close()

    assert via_proxy == []
    assert len(direct) == 1 and b"Bearer sentinel-bearer" in direct[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["localhost", "localhost.", "LOCALHOST"])
async def test_media_download_from_loopback_plaintext_skips_the_installed_proxy(monkeypatch, host):
    # is_relay_media_url matches on the normalized origin, so every spelling it hands the
    # bearer to must also skip the proxy.
    proxy, proxy_port, via_proxy = await _capture_server(_BAD_GATEWAY)
    connector, connector_port, direct = await _capture_server(
        b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 5\r\n\r\nmedia")
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)  # no OS proxy-exception lists
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{proxy_port}"})))
    client = RelayMediaClient(media_base_url(f"ws://localhost:{connector_port}/relay"), "gw-sentinel", "sentinel-secret")
    url = f"http://{host}:{connector_port}/relay/media/abc"
    assert client.is_relay_media_url(url)
    try:
        path = await client.download(url)
    finally:
        proxy.close()
        connector.close()

    assert via_proxy == []
    assert path and len(direct) == 1 and b"Authorization: Bearer " in direct[0]
    os.unlink(path)


@pytest.mark.asyncio
async def test_media_download_from_dotted_numeric_loopback_sends_nothing(monkeypatch):
    # ``127.0.0.1.`` is a name for the resolver, not an IP literal: the installed proxy
    # still routes it, so the bearer must not go with it.
    proxy, proxy_port, via_proxy = await _capture_server(_BAD_GATEWAY)
    connector, connector_port, direct = await _capture_server(_BAD_GATEWAY)
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)  # no OS proxy-exception lists
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{proxy_port}"})))
    client = RelayMediaClient(media_base_url(f"ws://127.0.0.1:{connector_port}/relay"), "gw-sentinel", "sentinel-secret")
    try:
        assert await client.download(f"http://127.0.0.1.:{connector_port}/relay/media/abc") is None
    finally:
        proxy.close()
        connector.close()

    assert direct == []
    assert via_proxy == []  # not a re-host the bearer may reach, and not a public address either


@pytest.mark.asyncio
async def test_media_redirect_to_dotted_numeric_loopback_reaches_the_proxy_without_the_bearer(monkeypatch):
    # ``127.0.0.1`` and ``127.0.0.1.`` share a normalized origin, but only the first hop goes
    # direct; the redirected one goes through the installed proxy in clear text.
    proxy, proxy_port, via_proxy = await _capture_server(_BAD_GATEWAY)
    location: list[bytes] = []
    connector, connector_port, direct = await _capture_server(lambda: location[0])
    location.append(f"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1.:{connector_port}/relay/media/abc\r\n"
                    "Content-Length: 0\r\n\r\n".encode())
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)  # no OS proxy-exception lists
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{proxy_port}"})))
    client = RelayMediaClient(media_base_url(f"ws://127.0.0.1:{connector_port}/relay"), "gw-sentinel", "sentinel-secret")
    try:
        assert await client.download(f"http://127.0.0.1:{connector_port}/relay/media/abc") is None
    finally:
        proxy.close()
        connector.close()

    assert len(direct) == 1 and b"Authorization: Bearer " in direct[0]
    assert len(via_proxy) == 1 and b"127.0.0.1.:" in via_proxy[0] and b"Authorization" not in via_proxy[0]


@pytest.mark.asyncio
async def test_media_redirect_on_localhost_keeps_the_bearer_and_skips_the_proxy(monkeypatch):
    proxy, proxy_port, via_proxy = await _capture_server(_BAD_GATEWAY)
    location: list[bytes] = []
    hops = []

    def reply() -> bytes:
        hops.append(None)
        if len(hops) == 1:
            return location[0]
        return b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 5\r\n\r\nmedia"

    connector, connector_port, direct = await _capture_server(reply)
    location.append(f"HTTP/1.1 302 Found\r\nLocation: http://localhost:{connector_port}/relay/media/other\r\n"
                    "Content-Length: 0\r\n\r\n".encode())
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)  # no OS proxy-exception lists
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{proxy_port}"})))
    client = RelayMediaClient(media_base_url(f"ws://localhost:{connector_port}/relay"), "gw-sentinel", "sentinel-secret")
    try:
        path = await client.download(f"http://localhost:{connector_port}/relay/media/abc")
    finally:
        proxy.close()
        connector.close()

    assert via_proxy == []
    assert path and len(direct) == 2 and all(b"Authorization: Bearer " in hop for hop in direct)
    os.unlink(path)


async def _redirecting_connector(target_host: str):
    """A loopback connector whose every answer is a 302 to ``target_host`` on its own port."""
    seen: list[bytes] = []
    port: list[int] = []

    async def handle(reader, writer):
        seen.append(await reader.read(65536))
        location = f"http://{target_host}:{port[0]}/relay/media/moved"
        writer.write(f"HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\n\r\n".encode())
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port.append(server.sockets[0].getsockname()[1])
    return server, port[0], seen


@pytest.mark.asyncio
@pytest.mark.parametrize("base_host, target_host", [("127.0.0.1", "127.0.0.1."), ("localhost", "localhost..")])
async def test_media_redirect_to_a_proxied_spelling_of_loopback_drops_the_bearer(monkeypatch, base_host, target_host):
    # The redirect keeps the normalized origin, so the redirect handler keeps the bearer, but
    # the hop is not dialled on this machine: the installed proxy carries it in clear text.
    proxy, proxy_port, via_proxy = await _capture_server(_BAD_GATEWAY)
    connector, connector_port, direct = await _redirecting_connector(target_host)
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda host: False)  # no system proxy exceptions
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{proxy_port}"})))
    client = RelayMediaClient(media_base_url(f"ws://{base_host}:{connector_port}/relay"), "gw-sentinel", "sentinel-secret")
    try:
        assert await client.download(f"http://{base_host}:{connector_port}/relay/media/abc") is None
    finally:
        proxy.close()
        connector.close()

    assert len(direct) == 1 and b"Authorization: Bearer " in direct[0]
    assert len(via_proxy) == 1 and b"Authorization" not in via_proxy[0]


@pytest.mark.skipif(not WEBSOCKETS_AVAILABLE, reason="websockets not installed")
@pytest.mark.asyncio
async def test_credentialed_ws_dial_to_loopback_plaintext_skips_the_env_proxy(monkeypatch):
    proxy, proxy_port, via_proxy = await _capture_server(_BAD_GATEWAY)
    connector, connector_port, direct = await _capture_server(_BAD_GATEWAY)
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)  # no OS proxy-exception lists
    monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{proxy_port}")
    t = WebSocketRelayTransport(f"ws://127.0.0.1:{connector_port}/relay", "discord", "bot1",
                                gateway_id="gw-sentinel", upgrade_secret="sentinel-secret")
    try:
        with pytest.raises(Exception, match="502"):
            await asyncio.wait_for(t.connect(), 10)
    finally:
        proxy.close()
        connector.close()

    assert via_proxy == []
    assert len(direct) == 1 and b"Authorization: Bearer " in direct[0]
