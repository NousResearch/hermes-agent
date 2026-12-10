"""``hermes gateway enroll`` sends its tokens only over TLS, or in plaintext only to loopback.

Enrollment posts the caller's identity token and the single-use enrollment token and receives the
per-gateway relay secret. The remote cases record requests instead of sending them; the loopback
case enrolls against a local stand-in connector.
"""

from __future__ import annotations

import io
import json
import threading
import urllib.request
from argparse import Namespace
from contextlib import redirect_stdout
from email.message import Message
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.response import addinfourl

import pytest

from hermes_cli import gateway_enroll


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    for k in ("GATEWAY_RELAY_URL", "GATEWAY_RELAY_ENROLL_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    monkeypatch.setattr("gateway.relay._resolve_relay_identity_token", lambda: "sentinel-identity")


def _enroll(connector_url: str) -> tuple[int, str]:
    args = Namespace(token="sentinel-enroll", connector_url=connector_url, gateway_id="gw-sentinel", wake_url=None)
    out = io.StringIO()
    code = 0
    with redirect_stdout(out):
        try:
            gateway_enroll.cmd_gateway_enroll(args)
        except SystemExit as exc:
            code = int(exc.code or 0)
    return code, out.getvalue()


@pytest.mark.parametrize("url", ["ws://relay.example/relay", "http://relay.example"])
def test_enroll_refuses_a_plaintext_remote_connector_before_sending_tokens(monkeypatch, url):
    sent, resolved = [], []
    monkeypatch.setattr(gateway_enroll, "open_tls_or_loopback_url",
                        lambda req, timeout=None: sent.append(req.full_url) or pytest.fail("request sent"))
    # Resolving the identity token may refresh it with the IdP: not for a URL that is refused anyway.
    monkeypatch.setattr("gateway.relay._resolve_relay_identity_token",
                        lambda: resolved.append(1) or "sentinel-identity")

    code, out = _enroll(url)

    assert code == 1
    assert sent == [] and resolved == []
    assert "wss://" in out and "https://" in out


class _Connector(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, format, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Connector.seen.append((self.path, self.headers.get("Authorization"), body.get("enrollmentToken")))
        data = json.dumps({"secret": "sentinel-secret", "deliveryKey": "sentinel-delivery",
                           "tenant": "sentinel-tenant", "gatewayId": "gw-sentinel"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_enroll_over_loopback_plaintext_still_works(tmp_path, monkeypatch):
    # A proxy in front of loopback would get the tokens in clear text; it must be skipped.
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": "http://127.0.0.1:9"})))
    server = HTTPServer(("127.0.0.1", 0), _Connector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Connector.seen = []
    try:
        code, out = _enroll(f"ws://127.0.0.1:{server.server_port}/relay")
    finally:
        server.shutdown()

    assert code == 0, out
    assert _Connector.seen == [("/relay/enroll", "Bearer sentinel-identity", "sentinel-enroll")]
    assert "GATEWAY_RELAY_SECRET=sentinel-secret" in (tmp_path / ".hermes" / ".env").read_text()


class _Reply(addinfourl):
    msg = "stand-in"  # urllib's error processor reads the status text


class _RedirectToPlaintext(urllib.request.BaseHandler):
    """In-process transport: ``https://`` answers 302 to plaintext, plaintext answers a secret."""

    handler_order = 490  # ahead of the real HTTP(S) handlers
    hops: list = []

    def _open(self, req):
        _RedirectToPlaintext.hops.append(req.full_url)
        headers = Message()
        if req.type == "https":
            headers["Location"] = "http://relay.example/relay/enroll"
            return _Reply(io.BytesIO(b""), headers, req.full_url, 302)
        return _Reply(io.BytesIO(b'{"secret":"sentinel-minted"}'), headers, req.full_url, 200)

    http_open = https_open = _open


def test_enroll_refuses_a_redirect_from_tls_to_plaintext(tmp_path, monkeypatch):
    _RedirectToPlaintext.hops = []
    monkeypatch.setattr(urllib.request, "_opener", urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _RedirectToPlaintext()))

    code, out = _enroll("wss://relay.example/relay")

    assert code == 1
    assert "redirect refused" in out
    assert _RedirectToPlaintext.hops == ["https://relay.example/relay/enroll"]
    assert not (tmp_path / ".hermes" / ".env").exists()
