"""The hosted connector tool-listing cache (``tools.connectors.portal.tools_cache``)."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

import pytest

from tools.connectors.gateway.errors import GatewayUnavailable
from tools.connectors.portal import tools_cache
from tools.connectors.portal.client import PortalConnectorClient
from tools.connectors.portal.errors import PortalConnectorUnavailable
from tools.connectors.portal.wire import ConnectorToolsListing


def _token(subject: str) -> str:
    claims = base64.urlsafe_b64encode(json.dumps({"sub": subject}).encode()).decode().rstrip("=")
    return f"header.{claims}.signature"


class _Portal:
    def __init__(self, facet: str):
        self.facet = facet
        self.calls = 0

    def origin(self) -> str:
        return "https://portal.example"

    def authorization_token(self) -> str:
        return _token("member-1")

    def tools(self, slug, *, if_none_match=None):
        self.calls += 1
        tool = {"slug": "GMAIL_FETCH_EMAILS", "name": "Fetch", "description": "", "facet": self.facet,
                "hints": [], "categories": [], "noAuth": False, "deprecated": False}
        return ConnectorToolsListing.model_validate(
            {"connector": slug, "toolkitVersion": "1", "etag": f'"{self.facet}"', "tools": [tool]})


def test_a_failed_cache_write_returns_the_fresh_listing_and_never_serves_the_old_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(tools_cache, "get_hermes_home", lambda: tmp_path)
    clock = iter([0.0, 10.0, 20.0])
    portal = _Portal("read")
    tools_cache.read_tools("gmail", client=portal, now=lambda: next(clock))

    def disk_full(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(tools_cache, "atomic_json_write", disk_full)
    portal.facet = "write"
    fresh = tools_cache.read_tools("gmail", client=portal, refresh=True, now=lambda: next(clock))
    assert (fresh.source, fresh.stale, fresh.tools[0].facet) == ("network", False, "write")

    # Within the TTL, a plain read must not fall back to the copy the failed write left behind.
    later = tools_cache.read_tools("gmail", client=portal, now=lambda: next(clock))
    assert (later.source, later.tools[0].facet, portal.calls) == ("network", "write", 3)


def test_a_listing_error_survives_a_cached_copy_that_cannot_be_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(tools_cache, "get_hermes_home", lambda: tmp_path)
    portal = _Portal("read")
    tools_cache.read_tools("gmail", client=portal)

    def gone(_slug, *, if_none_match=None):
        raise GatewayUnavailable("no such connector", code="connector_not_found", status=404)

    refused: list[Path] = []

    def read_only_directory(path, missing_ok=False):
        refused.append(path)
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(portal, "tools", gone)
    monkeypatch.setattr(Path, "unlink", read_only_directory)
    with pytest.raises(GatewayUnavailable):
        tools_cache.read_tools("gmail", client=portal, refresh=True)
    assert len(refused) == 1


class _PortalServer(ThreadingHTTPServer):
    """A real loopback Portal: keep-alive, a cookie on every answer, a listing per bearer (its etag is
    the bearer), 304 on a matching ``If-None-Match``. ``drop_reused`` closes a connection's second
    request unanswered, as a server timing out an idle connection does."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _PortalHandler)
        self.seen: list[dict] = []
        self.drop_reused = False

    def client(self, subject: str) -> PortalConnectorClient:
        return PortalConnectorClient(endpoint_resolver=lambda: f"http://127.0.0.1:{self.server_port}",
                                     header_provider=lambda _url: {"Authorization": f"Bearer {_token(subject)}"})


class _PortalHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _PortalServer
    requests_here = 0

    def _answer(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.requests_here += 1
        bearer = self.headers["Authorization"].removeprefix("Bearer ")
        etag = f'"{bearer}"'
        status = 304 if self.headers.get("If-None-Match") == etag else 200
        self.server.seen.append({"method": self.command, "connection": self.client_address, "bearer": bearer,
                                 "cookie": self.headers.get("Cookie"), "status": status})
        if self.server.drop_reused and (self.requests_here > 1 or self.command != "GET"):
            self.close_connection = True
            return
        tool = {"slug": "GMAIL_FETCH_EMAILS", "name": bearer, "description": "", "facet": "read",
                "hints": [], "categories": [], "noAuth": False, "deprecated": False}
        body = b"" if status == 304 else json.dumps(
            {"connector": "gmail", "toolkitVersion": "1", "etag": etag, "tools": [tool]}).encode()
        self.send_response(status)
        self.send_header("ETag", etag)
        self.send_header("Set-Cookie", f"session={bearer}; Path=/")
        if status != 304:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_PATCH = _answer

    def log_message(self, *_args):
        pass


@pytest.fixture
def portal_server(tmp_path, monkeypatch):
    monkeypatch.setattr(tools_cache, "get_hermes_home", lambda: tmp_path)
    server = _PortalServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


def test_unchanged_listings_are_not_rewritten_and_share_a_connection_but_no_identity(portal_server, tmp_path):
    def read(subject: str, at: float):
        listing = tools_cache.read_tools("gmail", client=portal_server.client(subject), refresh=True, now=lambda: at)
        assert [tool.name for tool in listing.tools] == [_token(subject)] and not listing.stale
        return listing

    def files():
        return {path: (path.stat().st_ino, path.stat().st_mtime_ns) for path in tmp_path.rglob("gmail.json")}

    read("ann", 0.0), read("ben", 0.0)
    stored = files()
    assert len(stored) == 2
    for subject in ("ann", "ben", "ann"):
        listing = read(subject, 10.0)
        assert (listing.source, listing.fetched_at) == ("revalidated", 10.0)
    assert files() == stored

    assert [seen["status"] for seen in portal_server.seen] == [200, 200, 304, 304, 304]
    assert [seen["bearer"] for seen in portal_server.seen] == [_token(s) for s in ("ann", "ben", "ann", "ben", "ann")]
    assert len({seen["connection"] for seen in portal_server.seen}) == 1
    # Reads in parallel never take each other's answer either.
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: read(("ann", "ben")[n % 2], 20.0), range(40)))
    assert {seen["cookie"] for seen in portal_server.seen} == {None}
    assert files() == stored

    # Past the TTL a 304 renews the stored copy, so plain reads are served from it again.
    expired = float(tools_cache.TTL_SECONDS)
    read("ann", expired)
    assert len(files().items() - stored.items()) == 1
    calls = len(portal_server.seen)
    plain = tools_cache.read_tools("gmail", client=portal_server.client("ann"), now=lambda: expired + 1)
    assert (plain.source, len(portal_server.seen)) == ("cache", calls)


def test_a_reused_connection_the_server_drops_costs_a_read_nothing_and_never_resends_a_write(portal_server):
    client = portal_server.client("ann")
    client.tools("gmail")
    portal_server.drop_reused = True
    assert client.tools("gmail").connector == "gmail"
    first, dropped, retried = [seen["connection"] for seen in portal_server.seen]
    assert first == dropped != retried

    with pytest.raises(PortalConnectorUnavailable):
        client.rename_account("ca_1", "work")
    writes = [seen["connection"] for seen in portal_server.seen if seen["method"] == "PATCH"]
    assert len(writes) == 1 and writes[0] not in (first, retried)
