"""Route-level contract test for POST /api/v1/hermes-mail/control.

The route itself is served by the Portal, not by this repo, so the regression worth
locking down is the wire contract the client depends on: verb, exact path, bearer
header, JSON body, success status, Content-Type, and response shape. A local fake
Portal mounts exactly that path and answers *every other* path with the Next.js
catch-all not-found page - the same HTML 404 the reported bug produced - so a client
regression in the prefix, path, or verb fails here instead of showing up as
"Hermes Mail returned HTTP 404." against production.

Hermetic: one loopback server, deterministic fixtures, no network, no credentials.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import pytest
import requests

from tools.hermes_mail_native import (
    HermesMailApiError,
    hermes_mail_control,
    hermes_mail_status,
)

ROUTE = "/api/v1/hermes-mail/control"
TOKEN = "tok-route-test"

# The success shape the control route is contracted to answer with (root-cause note (b)):
# 200 {view, links, expiresAt, syncState}.
STATUS_PAYLOAD: dict[str, Any] = {
    "view": {
        "inboxes": [
            {"inboxId": "austin@hermes.mail", "address": "austin@hermes.mail", "status": "active"},
        ],
        "defaultDomain": "hermes.mail",
        "outboundMode": "hold",
    },
    "links": {"subscribeUrl": "https://portal.test/mail/sub/abc123"},
    "expiresAt": "2027-01-01T13:00:00.000Z",
    "syncState": {"threads": 3, "drafts": 1, "held": 2},
}
THREAD_NOT_FOUND = {"code": "thread_not_found", "error": "No thread with that id."}
# The deployed catch-all page's shape: HTML, and self-identifying in a header.
CATCH_ALL_HTML = b"<!DOCTYPE html><html><body><h1>404</h1><p>This page could not be found.</p></body></html>"


@contextmanager
def fake_portal() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """A Portal that serves the control route at its real path and catch-alls everything else."""
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep pytest output clean
            pass

        def _record(self, body: bytes) -> dict[str, Any]:
            seen.append(
                {"method": self.command, "path": self.path, "headers": dict(self.headers), "raw_body": body}
            )
            return seen[-1]

        def _send(self, status: int, body: bytes, content_type: str, **extra: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in extra.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: object) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json; charset=utf-8")

        def _catch_all(self) -> None:
            self._send(404, CATCH_ALL_HTML, "text/html; charset=utf-8", x_matched_path="/[...notFound]")

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self._record(body)
            if self.path != ROUTE:
                return self._catch_all()
            try:
                action = json.loads(body or b"{}")
            except ValueError:
                return self._json(400, {"code": "invalid_request", "error": "Body was not JSON."})
            if action.get("kind") == "status":
                return self._json(200, STATUS_PAYLOAD)
            if action.get("kind") == "get_thread":
                return self._json(404, THREAD_NOT_FOUND)
            return self._json(200, {"view": {"inboxes": []}})

        def do_GET(self) -> None:
            self._record(b"")
            if self.path != ROUTE:
                return self._catch_all()
            self._send(405, b'{"code": "method_not_allowed"}', "application/json", Allow="POST")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def repro(origin: str, body: dict[str, Any]) -> requests.Response:
    """The original repro request, byte for byte: same method, path, headers, and body."""
    return requests.post(
        f"{origin}{ROUTE}",
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        json=body,
        timeout=5.0,
    )


def via_client(origin: str, action: dict[str, Any]):
    return hermes_mail_control(
        action,
        origin_resolver=lambda: origin,
        token_resolver=lambda: TOKEN,
        request_fn=requests.post,
        timeout=5.0,
    )


def test_the_status_request_that_used_to_404_succeeds_with_json_and_the_contract_fields() -> None:
    with fake_portal() as (origin, seen):
        response = repro(origin, {"kind": "status"})
        assert response.status_code != 404
        assert response.status_code == 200
        assert response.headers["Content-Type"].startswith("application/json")
        payload = response.json()
        assert set(payload) >= {"view", "links", "expiresAt", "syncState"}
        assert payload["view"]["inboxes"][0]["address"] == "austin@hermes.mail"
        assert isinstance(payload["links"], dict)
        assert isinstance(payload["expiresAt"], str)
        assert payload["syncState"] == {"threads": 3, "drafts": 1, "held": 2}

        # What actually went over the wire: POST to the registered path, bearer, JSON body.
        entry = seen[-1]
        assert entry["method"] == "POST"
        assert entry["path"] == ROUTE
        assert entry["headers"]["Authorization"] == f"Bearer {TOKEN}"
        assert entry["headers"]["Content-Type"] == "application/json"
        assert json.loads(entry["raw_body"]) == {"kind": "status"}


def test_the_client_reaches_that_exact_route_and_parses_the_response() -> None:
    with fake_portal() as (origin, seen):
        result = hermes_mail_status(
            origin_resolver=lambda: origin,
            token_resolver=lambda: TOKEN,
            request_fn=requests.post,
        )
        # A wrong prefix, path, or verb would land on the catch-all and raise not_enabled here.
        assert seen[-1]["path"] == ROUTE
        assert seen[-1]["method"] == "POST"
        assert result.view is not None
        assert result.view["inboxes"][0]["address"] == "austin@hermes.mail"
        assert result.links == {"subscribeUrl": "https://portal.test/mail/sub/abc123"}
        assert result.expires_at == "2027-01-01T13:00:00.000Z"
        assert result.sync_state == {"threads": 3, "drafts": 1, "held": 2}


def test_a_missing_thread_still_404s_with_the_typed_error_body() -> None:
    """The suite must not degenerate into a route that never 404s."""
    with fake_portal() as (origin, seen):
        response = repro(origin, {"kind": "get_thread", "threadId": "no-such-thread"})
        assert response.status_code == 404
        assert response.headers["Content-Type"].startswith("application/json")
        payload = response.json()
        assert payload["code"] == "thread_not_found"
        assert isinstance(payload["error"], str) and payload["error"]
        assert seen[-1]["path"] == ROUTE  # a real handler answered, not the catch-all

        with pytest.raises(HermesMailApiError) as exc_info:
            via_client(origin, {"kind": "get_thread", "threadId": "no-such-thread"})
        assert exc_info.value.status == 404
        assert exc_info.value.code == "thread_not_found"


def test_a_wrong_method_on_the_route_is_405_and_not_the_catch_all_page() -> None:
    with fake_portal() as (origin, seen):
        response = requests.get(f"{origin}{ROUTE}", timeout=5.0)
        assert response.status_code == 405
        assert "POST" in response.headers.get("Allow", "")
        assert seen[-1]["method"] == "GET"


def test_an_unregistered_path_is_still_the_catch_all_html_404() -> None:
    """Documents the other 404: an un-deployed route family, which the client reads as not_enabled."""
    with fake_portal() as (origin, _seen):
        response = requests.post(f"{origin}/api/v1/hermes-mail/not-a-route", json={"kind": "status"}, timeout=5.0)
        assert response.status_code == 404
        assert response.headers["Content-Type"].startswith("text/html")
        assert response.headers["x-matched-path"] == "/[...notFound]"

        # A wrong prefix is the same failure the bug produced: the client must read it as not_enabled.
        with pytest.raises(HermesMailApiError) as exc_info:
            via_client(f"{origin}/api/v2", {"kind": "status"})
        assert exc_info.value.code == "not_enabled"
