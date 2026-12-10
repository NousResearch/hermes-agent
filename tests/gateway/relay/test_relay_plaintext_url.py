"""A relay URL that would carry credentials in plaintext to another host is refused.

Self-provisioning posts the identity token and receives the per-gateway secret; the policy and
link routes and the WebSocket upgrade carry a bearer minted from that secret. Each of them goes
over TLS, or over plaintext only to loopback (local connectors in development and tests). Remote
hosts are never contacted here: the openers are replaced with recorders, and the loopback cases
talk to a local stand-in connector.
"""

from __future__ import annotations

import io
import json
import os
import threading
import urllib.error
import urllib.request
from email.message import Message
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.response import addinfourl

import pytest

from gateway import relay
from gateway.relay import link
import gateway.relay.ws_transport as ws_transport_mod
from gateway.relay.ws_transport import WEBSOCKETS_AVAILABLE, WebSocketRelayTransport

_REMOTE_PLAINTEXT = ("ws://relay.example/relay", "http://relay.example")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in (
        "GATEWAY_RELAY_URL", "GATEWAY_RELAY_ID", "GATEWAY_RELAY_SECRET", "GATEWAY_RELAY_DELIVERY_KEY",
        "GATEWAY_RELAY_ENDPOINT", "GATEWAY_RELAY_ROUTE_KEYS", "GATEWAY_RELAY_PLATFORM", "GATEWAY_RELAY_BOT_ID",
        "GATEWAY_RELAY_PLATFORMS", "GATEWAY_RELAY_BOT_IDS", "GATEWAY_RELAY_INSTANCE_ID", "GATEWAY_RELAY_WAKE_URL",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("gateway.run._load_gateway_config", dict, raising=False)
    monkeypatch.setattr(relay, "_last_provision_problem", None)


@pytest.fixture
def sent(monkeypatch):
    """Record every credentialed request instead of sending it."""
    calls: list[tuple[str, str]] = []

    def _record(req, timeout=None):
        calls.append((req.full_url, req.get_header("Authorization") or ""))
        raise urllib.error.URLError("recorded, not sent")

    monkeypatch.setattr("gateway.relay.open_tls_or_loopback_url", _record)
    monkeypatch.setattr("gateway.relay.link.open_credentialed_url", _record)
    return calls


class _Connector(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, format, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        _Connector.seen.append((self.path, self.headers.get("Authorization")))
        data = json.dumps({"secret": "sentinel-secret", "deliveryKey": "sentinel-delivery",
                           "tenant": "sentinel-tenant", "gatewayId": "gw-sentinel"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def local_connector():
    server = HTTPServer(("127.0.0.1", 0), _Connector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Connector.seen = []
    yield server.server_port
    server.shutdown()


@pytest.mark.parametrize("url", _REMOTE_PLAINTEXT)
def test_self_provision_never_sends_the_identity_token_in_plaintext_to_a_remote_host(monkeypatch, sent, url):
    monkeypatch.setenv("GATEWAY_RELAY_URL", url)
    resolved = []
    monkeypatch.setattr(relay, "_resolve_relay_identity_token", lambda: resolved.append(1) or "sentinel-identity")

    assert relay.self_provision_relay() is False

    assert sent == [] and resolved == []
    assert "wss://" in (relay.relay_provision_problem() or "")
    assert not os.environ.get("GATEWAY_RELAY_SECRET")


def test_self_provision_over_loopback_plaintext_still_provisions(monkeypatch, local_connector):
    monkeypatch.setenv("GATEWAY_RELAY_URL", f"ws://127.0.0.1:{local_connector}/relay")
    monkeypatch.setattr(relay, "_resolve_relay_identity_token", lambda: "sentinel-identity")

    assert relay.self_provision_relay() is True

    assert _Connector.seen == [("/relay/provision", "Bearer sentinel-identity")]
    assert os.environ["GATEWAY_RELAY_SECRET"] == "sentinel-secret"


class _Reply(addinfourl):
    msg = "stand-in"  # urllib's error processor reads the status text


def _redirecting_opener(location: str, hops: list):
    """An installed urllib opener whose transport answers every request to ``relay.example`` or
    loopback in-process: the first request gets a 302 to ``location``, any later one the
    connector's credentials. Nothing reaches the network."""

    class _Transport(urllib.request.BaseHandler):
        handler_order = 490  # ahead of the real HTTP(S) handlers

        def _open(self, req):
            hops.append(req.full_url)
            headers = Message()
            body, code = b'{"secret":"sentinel-minted","deliveryKey":"d","tenant":"t","gatewayId":"g"}', 200
            if len(hops) == 1:
                headers["Location"], body, code = location, b"", 302
            return _Reply(io.BytesIO(body), headers, req.full_url, code)

        http_open = https_open = _open

    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _Transport())


@pytest.mark.parametrize("dial_url, location", [
    ("wss://relay.example/relay", "http://relay.example/relay/provision?sig=sentinel-query"),
    ("wss://relay.example/relay", "http://127.0.0.1:9/relay/provision?sig=sentinel-query"),
    ("ws://127.0.0.1:9/relay", "http://relay.example/relay/provision?sig=sentinel-query"),
])
def test_self_provision_refuses_a_redirect_to_a_plaintext_hop(monkeypatch, dial_url, location):
    hops: list = []
    monkeypatch.setattr(urllib.request, "_opener", _redirecting_opener(location, hops))
    monkeypatch.setenv("GATEWAY_RELAY_URL", dial_url)
    monkeypatch.setattr(relay, "_resolve_relay_identity_token", lambda: "sentinel-identity")

    assert relay.self_provision_relay() is False

    assert len(hops) == 1  # the plaintext hop is never opened
    problem = relay.relay_provision_problem() or ""
    # The reason names the refused origin, not the server-supplied path or query.
    assert "redirect refused" in problem and "sentinel-query" not in problem
    assert not os.environ.get("GATEWAY_RELAY_SECRET")


def test_self_provision_follows_a_redirect_that_stays_on_tls(monkeypatch):
    hops: list = []
    monkeypatch.setattr(urllib.request, "_opener", _redirecting_opener("https://relay-2.example/relay/provision", hops))
    monkeypatch.setenv("GATEWAY_RELAY_URL", "wss://relay.example/relay")
    monkeypatch.setattr(relay, "_resolve_relay_identity_token", lambda: "sentinel-identity")

    assert relay.self_provision_relay() is True

    assert hops == ["https://relay.example/relay/provision", "https://relay-2.example/relay/provision"]
    assert os.environ["GATEWAY_RELAY_SECRET"] == "sentinel-minted"


def test_policy_is_not_posted_in_plaintext_to_a_remote_host(monkeypatch):
    monkeypatch.setenv("GATEWAY_RELAY_URL", "ws://relay.example/relay")
    monkeypatch.setenv("GATEWAY_RELAY_ID", "gw-sentinel")
    monkeypatch.setenv("GATEWAY_RELAY_SECRET", "sentinel-secret")
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "discord")
    monkeypatch.setattr("gateway.run._load_gateway_config",
                        lambda: {"discord": {"require_mention": True}}, raising=False)
    posted = []
    monkeypatch.setattr(relay, "_post_policy", lambda **kw: posted.append(kw["policy_url"]) or 200)

    assert relay.send_relay_policy() is False
    assert posted == []


@pytest.mark.parametrize("action", ["request", "status"])
@pytest.mark.parametrize("pinned_secret", [True, False], ids=["pinned-secret", "no-secret"])
def test_link_request_refuses_a_plaintext_remote_relay(monkeypatch, sent, pinned_secret, action):
    # Without a pinned secret the gateway can never provision one for this URL, so the
    # answer must name the URL, not "not connected yet, wait a minute".
    monkeypatch.setenv("GATEWAY_RELAY_URL", "ws://relay.example/relay")
    if pinned_secret:
        monkeypatch.setenv("GATEWAY_RELAY_ID", "gw-sentinel")
        monkeypatch.setenv("GATEWAY_RELAY_SECRET", "sentinel-secret")
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "telegram")
    monkeypatch.setenv("GATEWAY_RELAY_BOT_IDS", json.dumps({"telegram": {"botId": "42", "username": "@SentinelBot"}}))

    result = link.relay_link_verb({"action": action, "platform": "telegram"})

    assert result["ok"] is False and result["error"] == "relay_url_not_encrypted"
    assert "wss://" in result["message"]
    assert sent == []


@pytest.fixture
def dials(monkeypatch):
    seen: list[tuple[str, dict]] = []

    async def _connect(url, **kwargs):
        seen.append((url, kwargs.get("additional_headers") or {}))
        raise OSError("recorded, not dialed")

    monkeypatch.setattr(ws_transport_mod.websockets, "connect", _connect)
    monkeypatch.setattr(ws_transport_mod, "_LoopbackConnect", _connect)
    return seen


@pytest.mark.skipif(not WEBSOCKETS_AVAILABLE, reason="websockets not installed")
@pytest.mark.asyncio
async def test_ws_upgrade_with_credentials_is_not_dialed_in_plaintext_to_a_remote_host(dials):
    t = WebSocketRelayTransport("ws://relay.example/relay", "discord", "bot1",
                                gateway_id="gw-sentinel", upgrade_secret="sentinel-secret")
    with pytest.raises(ConnectionError, match="wss://"):
        await t.connect()
    assert dials == []


@pytest.mark.skipif(not WEBSOCKETS_AVAILABLE, reason="websockets not installed")
@pytest.mark.asyncio
@pytest.mark.parametrize("url, creds, authorized", [
    ("wss://relay.example/relay", True, True),
    ("ws://127.0.0.1:9/relay", True, True),
    ("ws://relay.example/relay", False, False),
])
async def test_ws_dial_proceeds_over_tls_loopback_or_without_credentials(dials, url, creds, authorized):
    kwargs = {"gateway_id": "gw-sentinel", "upgrade_secret": "sentinel-secret"} if creds else {}
    t = WebSocketRelayTransport(url, "discord", "bot1", **kwargs)
    with pytest.raises(OSError, match="recorded"):
        await t.connect()
    assert [(u, "Authorization" in h) for u, h in dials] == [(url, authorized)]
