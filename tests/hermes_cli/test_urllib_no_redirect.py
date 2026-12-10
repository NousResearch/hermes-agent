"""``open_credentialed_url(follow_redirects=False)`` refuses every redirect on the wire.

A credential whose request must reach exactly the URL it was built for (the Gemini mint) gets
the 3xx back as an ``HTTPError``; the redirect target never receives a request, same origin
or not.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import urllib.error
import urllib.request

import pytest

from hermes_cli.urllib_security import open_credentialed_url


class _Handler(BaseHTTPRequestHandler):
    redirect_to = ""
    sent: list[str] = []  # paths that reached the redirecting source
    seen: list[str] = []  # paths that reached the redirect target

    def do_GET(self):
        if self.path.startswith("/redirect"):
            type(self).sent.append(self.path)
            self.send_response(302)
            self.send_header("Location", type(self).redirect_to)
            self.end_headers()
            return
        type(self).seen.append(self.path)
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


@pytest.mark.parametrize("cross_origin", [True, False], ids=["cross-origin", "same-origin"])
def test_follow_redirects_false_surfaces_302_and_never_contacts_target(cross_origin):
    source = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    sink = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    for server in (source, sink):
        Thread(target=server.serve_forever, daemon=True).start()
    _Handler.sent = []
    _Handler.seen = []
    # localhost vs 127.0.0.1: a different origin on the same machine.
    _Handler.redirect_to = (f"http://localhost:{sink.server_port}/sink" if cross_origin
                            else f"http://127.0.0.1:{source.server_port}/sink")
    request = urllib.request.Request(
        f"http://127.0.0.1:{source.server_port}/redirect",
        headers={"Authorization": "Bearer secret"},
    )
    try:
        with pytest.raises(urllib.error.HTTPError) as refused:
            open_credentialed_url(request, timeout=5, follow_redirects=False)
        refused.value.close()
    finally:
        source.shutdown()
        sink.shutdown()

    assert refused.value.code == 302
    assert len(_Handler.sent) == 1
    assert _Handler.seen == []


class _MalformedLocationHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(302)
        self.send_header("Location", "http://[::1")  # an unclosed IPv6 authority
        self.end_headers()

    def log_message(self, format, *args):
        pass


def test_follow_redirects_false_refuses_a_malformed_location_as_http_error():
    # The base redirect handler parses Location before deciding; a malformed one must still
    # surface as the refusal, never as a stray ValueError.
    source = ThreadingHTTPServer(("127.0.0.1", 0), _MalformedLocationHandler)
    Thread(target=source.serve_forever, daemon=True).start()
    request = urllib.request.Request(f"http://127.0.0.1:{source.server_port}/redirect")
    try:
        with pytest.raises(urllib.error.HTTPError) as refused:
            open_credentialed_url(request, timeout=5, follow_redirects=False)
        refused.value.close()
    finally:
        source.shutdown()

    assert refused.value.code == 302
