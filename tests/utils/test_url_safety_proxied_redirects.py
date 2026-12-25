"""SSRF-safe httpx clients re-check a redirect before following it, proxied or not.

The connect-time guard dials a vetted IP for direct connections; a hop that leaves through a
proxy mount never reaches it. These rows drive the real clients through a stand-in forward proxy
on loopback that answers every request itself, so nothing leaves the machine.
"""

from __future__ import annotations

import http.server
import threading

import pytest

from utils.url_safety import SSRFConnectionBlocked, create_ssrf_safe_async_client, create_ssrf_safe_client

START = "http://media.example/start"
INTERNAL = "http://127.0.0.1:9/internal"
PUBLIC = "http://cdn.example/final"
_PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy")


class _StandInProxy(http.server.BaseHTTPRequestHandler):
    """Answers absolute-form GETs itself: ``START`` redirects to the server's ``location``."""

    def do_GET(self):
        self.server.seen.append(self.path)
        if self.path == START:
            self.send_response(302)
            self.send_header("Location", self.server.location)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = b"final-body"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def proxy(monkeypatch, public_dns):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StandInProxy)
    server.seen, server.location = [], INTERNAL
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for name in _PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{server.server_address[1]}")
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_sync_client_refuses_a_proxied_redirect_to_an_internal_address(proxy):
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            client.get(START)
    assert proxy.seen == [START]


@pytest.mark.asyncio
async def test_async_client_refuses_a_proxied_redirect_to_an_internal_address(proxy):
    async with create_ssrf_safe_async_client(timeout=5, follow_redirects=True) as client:
        with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
            await client.get(START)
    assert proxy.seen == [START]


def test_image_reference_download_refuses_a_proxied_redirect_to_an_internal_address(proxy):
    """A caller that builds the client with ``follow_redirects=True`` and no hook of its own."""
    import plugins.image_gen.openai as openai_images

    with pytest.raises(SSRFConnectionBlocked, match="Blocked redirect"):
        openai_images._load_image_bytes(START)
    assert proxy.seen == [START]


def test_a_proxied_redirect_to_a_public_address_is_still_followed(proxy):
    proxy.location = PUBLIC
    with create_ssrf_safe_client(timeout=5, follow_redirects=True) as client:
        response = client.get(START)
    assert (response.status_code, response.content) == (200, b"final-body")
    assert proxy.seen == [START, PUBLIC]


@pytest.mark.asyncio
async def test_async_proxied_redirect_to_a_public_address_is_still_followed(proxy):
    proxy.location = PUBLIC
    async with create_ssrf_safe_async_client(timeout=5, follow_redirects=True) as client:
        response = await client.get(START)
    assert (response.status_code, response.content) == (200, b"final-body")
    assert proxy.seen == [START, PUBLIC]


def test_a_client_that_does_not_follow_redirects_still_returns_the_3xx(proxy):
    """Callers that walk redirects themselves read ``Location`` from this response."""
    with create_ssrf_safe_client(timeout=5, follow_redirects=False) as client:
        response = client.get(START)
    assert (response.status_code, response.headers["location"]) == (302, INTERNAL)
    assert proxy.seen == [START]


def test_the_callers_own_response_hooks_run_before_the_refusal(proxy):
    calls = []
    with create_ssrf_safe_client(timeout=5, follow_redirects=True,
                                 event_hooks={"response": [lambda r: calls.append(r.status_code)]}) as client:
        with pytest.raises(SSRFConnectionBlocked):
            client.get(START)
    assert calls == [302]
