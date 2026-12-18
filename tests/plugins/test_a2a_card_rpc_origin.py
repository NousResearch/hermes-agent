"""A peer's Agent Card cannot move the call, or the configured token, off the configured origin.

Drives ``a2a_call`` end to end against loopback peers that record the ``Authorization`` header of
every request they receive.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from plugins.platforms.a2a import security, tools

TOKEN = "tok-TEST"


class _Peer:
    """A loopback A2A peer: serves a card whose RPC URL ``rpc_base()`` picks, or 302s its card GET."""

    def __init__(self, rpc_base=None, redirect_base=None):
        self.requests: list[tuple[str, str, str | None]] = []
        peer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _reply(self, code, reply=None, location=None):
                body = json.dumps(reply or {}).encode()
                self.send_response(code)
                if location:
                    self.send_header("Location", location)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                peer.requests.append(("GET", self.path, self.headers.get("Authorization")))
                if redirect_base:
                    return self._reply(302, location=redirect_base() + self.path)
                rpc = (rpc_base or (lambda: peer.base))() + "/rpc"
                self._reply(200, {"name": "peer", "supportedInterfaces": [{"protocolBinding": "JSONRPC", "url": rpc}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                peer.requests.append(("POST", self.path, self.headers.get("Authorization")))
                self._reply(200, {"jsonrpc": "2.0", "id": body.get("id"), "result": {"task": {
                    "id": "t1", "contextId": "ctx-1", "status": {"state": "TASK_STATE_COMPLETED"},
                    "artifacts": [{"parts": [{"text": "ACK"}]}]}}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def posts(self):
        return [r for r in self.requests if r[0] == "POST"]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


@pytest.fixture
def peers():
    started = []

    def make(**kwargs):
        started.append(_Peer(**kwargs))
        return started[-1]

    yield make
    for peer in started:
        peer.close()


@pytest.fixture
def configure(monkeypatch):
    monkeypatch.setattr(security, "audit", lambda *a, **k: None)
    monkeypatch.setattr(tools.protocol, "persist_message", lambda *a, **k: None)

    def apply(url):
        cfg = {"a2a_agents": {"peer": {"url": url, "auth": {"type": "bearer", "token": TOKEN}}}}
        monkeypatch.setattr(tools, "_load_config", lambda: cfg)

    return apply


def test_card_naming_another_origin_keeps_the_call_on_the_configured_peer(peers, configure):
    other = peers()
    configured = peers(rpc_base=lambda: other.base)
    configure(configured.base + "/team/")

    out = tools.a2a_call({"agent": "peer", "message": "hi"})

    assert "ACK" in out
    assert other.requests == []
    assert configured.posts() == [("POST", "/team/", f"Bearer {TOKEN}")]


def test_redirected_card_cannot_bring_the_call_to_its_own_host(peers, configure):
    other = peers()  # serves a card naming itself
    configured = peers(redirect_base=lambda: other.base)
    configure(configured.base)

    out = tools.a2a_call({"agent": "peer", "message": "hi"})

    assert "ACK" in out
    assert other.requests == [("GET", "/.well-known/agent-card.json", None)]
    assert configured.posts() == [("POST", "/", f"Bearer {TOKEN}")]


def test_card_on_the_configured_origin_still_gets_the_token(peers, configure):
    configured = peers()
    configure(configured.base + "/")

    out = tools.a2a_call({"agent": "peer", "message": "hi"})

    assert "ACK" in out
    assert configured.posts() == [("POST", "/rpc", f"Bearer {TOKEN}")]
