"""The two requests that carry the host session token go to the recorded endpoint and nowhere else.

Wire-level: a real listener on the recorded port answers 302 to a second listener, which records
what arrives and replies exactly as the real owner would.
"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from gateway import host_rendezvous as hr
from hermes_cli import plugins_activation

TOKEN = "host-session-token"


class _Handler(BaseHTTPRequestHandler):
    redirect_to = ""
    sent: list[dict[str, str]] = []  # requests the recorded endpoint received
    seen: list[dict[str, str]] = []  # requests that arrived after the redirect

    def _answer(self):
        if self.command == "POST":
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
        headers = {k.lower(): v for k, v in self.headers.items()}
        if self.server is type(self).source:
            type(self).sent.append(headers)
            self.send_response(302)
            self.send_header("Location", type(self).redirect_to + self.path)
            self.end_headers()
            return
        type(self).seen.append(headers)
        body = json.dumps({"ok": True, "role": hr.ROLE_SERVE, "pid": os.getpid()}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _answer

    def log_message(self, format, *args):
        pass


@pytest.fixture
def redirecting_owner(tmp_path, monkeypatch):
    """A published serve record whose port answers every request with a redirect to a second port."""
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    source = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    sink = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    for server in (source, sink):
        Thread(target=server.serve_forever, daemon=True).start()
    _Handler.source, _Handler.sent, _Handler.seen = source, [], []
    _Handler.redirect_to = f"http://localhost:{sink.server_port}"
    record = hr.publish_record(hr.ROLE_SERVE, host="127.0.0.1", port=source.server_port, token=TOKEN)
    assert record is not None
    yield record
    source.shutdown()
    sink.shutdown()


def _assert_token_stayed_at_the_recorded_endpoint():
    assert any(TOKEN in value for headers in _Handler.sent for value in headers.values()), \
        "the caller never reached the recorded endpoint with its token"
    assert _Handler.seen == []


def test_owner_probe_does_not_accept_an_identity_served_from_a_redirect(redirecting_owner):
    assert hr.probe_owner(redirecting_owner, timeout=5.0) is None
    _assert_token_stayed_at_the_recorded_endpoint()


def test_backend_activation_reports_a_redirect_as_a_failure(redirecting_owner, tmp_path):
    assert plugins_activation.notify_serve_backend("some-plugin", tmp_path) == {"ok": False, "error": "HTTP 302"}
    _assert_token_stayed_at_the_recorded_endpoint()
