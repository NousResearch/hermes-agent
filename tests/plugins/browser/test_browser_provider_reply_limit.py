"""A cloud browser vendor's reply is read up to a limit, not for as long as bytes arrive."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from agent.browser_registry import get_provider
from hermes_cli.plugins import _ensure_plugins_discovered
from plugins.browser.browser_use import provider as browser_use

_SESSION = {"id": "s-1", "cdpUrl": "ws://vendor.example/s-1", "connectUrl": "ws://vendor.example/s-1"}
_CHUNK = b" " * (1024 * 1024)
_PADDING_CHUNKS = 64


@pytest.fixture
def vendor():
    """A loopback vendor API. ``padding`` MiB of blanks follow a valid reply. With ``redirects`` set,
    that many redirects carry the padding instead, and the reply they lead to has none."""

    class Handler(BaseHTTPRequestHandler):
        def _reply(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.dumps(_SESSION).encode()
            padding = self.server.padding
            if self.server.redirects:
                self.server.redirects -= 1
                self.server.padding = padding if self.server.redirects else 0
                body = b"moved"
                self.send_response(302)
                self.send_header("Location", "/moved")
            else:
                self.send_response(self.server.status)
            self.send_header("Content-Length", str(len(body) + padding * len(_CHUNK)))
            self.end_headers()
            try:
                self.wfile.write(body)
                for _ in range(padding):
                    self.wfile.write(_CHUNK)
                    self.server.padding_sent += 1
            except OSError:
                pass  # the client hung up, which is what the limit is for

        do_GET = do_POST = do_PATCH = do_DELETE = _reply

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.padding, server.redirects, server.status, server.padding_sent = _PADDING_CHUNKS, 0, 200, 0
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


def _provider(name, server, monkeypatch, *, managed=False):
    _ensure_plugins_discovered()
    provider = get_provider(name)
    base_url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    monkeypatch.setenv("FIRECRAWL_API_URL", base_url)
    if name != "firecrawl":
        config = {"api_key": "k", "project_id": "p", "base_url": base_url, "managed_mode": managed}
        monkeypatch.setattr(provider, "_get_config_or_none", lambda **_kw: config)
    return provider


@pytest.mark.parametrize("name", ["browser-use", "browserbase", "firecrawl"])
def test_an_ordinary_reply_creates_and_releases_a_session(name, vendor, monkeypatch):
    vendor.padding = 0
    provider = _provider(name, vendor, monkeypatch)
    assert provider.create_session("t")["bb_session_id"] == "s-1"
    assert provider.close_session("s-1") is True


@pytest.mark.parametrize("name", ["browser-use", "browserbase", "firecrawl"])
@pytest.mark.parametrize("status", [200, 500])
def test_an_oversized_create_reply_is_refused_before_it_is_read_whole(name, status, vendor, monkeypatch):
    vendor.status = status
    provider = _provider(name, vendor, monkeypatch)
    with pytest.raises(RuntimeError, match="reply is larger than"):
        provider.create_session("t")
    assert vendor.padding_sent < _PADDING_CHUNKS


# One redirect past the limit alone, and several that only pass it together.
@pytest.mark.parametrize(("redirects", "padding"), [(1, _PADDING_CHUNKS), (4, 6)])
def test_redirect_replies_count_towards_the_limit(redirects, padding, vendor, monkeypatch):
    vendor.redirects, vendor.padding = redirects, padding
    provider = _provider("browserbase", vendor, monkeypatch)
    with pytest.raises(RuntimeError, match="reply is larger than"):
        provider.create_session("t")
    assert vendor.padding_sent < redirects * padding


def test_an_ordinary_redirect_is_still_followed(vendor, monkeypatch):
    vendor.redirects, vendor.padding = 1, 0
    provider = _provider("browserbase", vendor, monkeypatch)
    assert provider.create_session("t")["bb_session_id"] == "s-1"


def test_an_oversized_release_reply_is_not_read_whole(vendor, monkeypatch):
    _provider("browserbase", vendor, monkeypatch).close_session("s-1")
    assert 0 < vendor.padding_sent < _PADDING_CHUNKS


def test_a_managed_create_keeps_its_idempotency_key_after_an_oversized_conflict(vendor, monkeypatch):
    # The reply may have said "already in progress", so a retry must not start a second session.
    vendor.status = 409
    monkeypatch.setattr(browser_use, "_pending_create_keys", {})
    provider = _provider("browser-use", vendor, monkeypatch, managed=True)
    with pytest.raises(OSError, match="reply is larger than"):
        provider.create_session("t")
    assert list(browser_use._pending_create_keys) == ["t"]
