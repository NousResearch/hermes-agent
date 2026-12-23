"""The GitHub transport: no redirects, one host, bounded time, JSON only.

A local HTTP server on 127.0.0.1 stands in for the API; a second one stands in for any other
host and must never see a request.
"""
from __future__ import annotations

import http.client
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.ci.docker_preview import github


class Server:
    """Answers ``routes[(method, path)] = (status, headers, body bytes)``; records requests."""

    def __init__(self):
        self.routes: dict = {}
        self.requests: list[dict] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                server.requests.append({"method": self.command, "path": self.path,
                                        "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
                status, headers, payload = server.routes.get((self.command, self.path), (404, {}, b""))
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = do_PATCH = do_HEAD = _serve

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def api():
    server = Server()
    yield server
    server.close()


@pytest.fixture
def elsewhere():
    server = Server()
    yield server
    server.close()


def raised(call):
    """The exception ``call`` raised (None when it returned), so the type is an assertion."""
    try:
        call()
    except Exception as error:
        return error
    return None


def test_get_sends_the_api_headers_and_returns_the_parsed_body(api):
    api.routes[("GET", "/repos/o/r/pulls/1?a=1&b=two")] = (200, {"Content-Type": "application/json"}, b'{"number": 1}')

    status, data = github.http_fetch(api.base, "tok")("GET", "/repos/o/r/pulls/1?a=1&b=two", None)

    assert (status, data) == (200, {"number": 1})
    [request] = api.requests
    assert request["path"] == "/repos/o/r/pulls/1?a=1&b=two"
    assert request["headers"].get("accept") == "application/vnd.github+json"
    assert request["headers"].get("x-github-api-version") == "2022-11-28"
    assert request["headers"].get("authorization") == "Bearer tok"
    assert request["headers"].get("user-agent") == "hermes-docker-preview"
    assert "content-type" not in request["headers"]
    assert request["body"] == b""


@pytest.mark.parametrize(("method", "status"), [("POST", 201), ("PATCH", 200)])
def test_writes_send_a_json_body_with_the_api_headers(api, method, status):
    api.routes[(method, "/repos/o/r/issues/comments/7")] = (status, {}, b'{"id": 7}')

    answer = github.http_fetch(api.base, "tok")(method, "/repos/o/r/issues/comments/7", {"body": "hi `x`"})

    assert answer == (status, {"id": 7})
    [request] = api.requests
    assert request["method"] == method
    assert json.loads(request["body"]) == {"body": "hi `x`"}
    assert request["headers"].get("content-type") == "application/json"
    assert request["headers"].get("accept") == "application/vnd.github+json"
    assert request["headers"].get("x-github-api-version") == "2022-11-28"


@pytest.mark.parametrize("token", [None, ""])
def test_no_token_sends_no_authorization(api, token):
    api.routes[("GET", "/x")] = (200, {}, b"{}")

    github.http_fetch(api.base, token)("GET", "/x", None)

    assert "authorization" not in api.requests[0]["headers"]


@pytest.mark.parametrize("status", [401, 403, 404, 422, 500])
def test_an_http_error_answers_its_status_without_a_body(api, status):
    api.routes[("GET", "/x")] = (status, {}, b'{"message": "no"}')

    assert github.http_fetch(api.base, "tok")("GET", "/x", None) == (status, None)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_is_an_error_and_its_location_is_never_requested(api, elsewhere, status):
    elsewhere.routes[("GET", "/stolen")] = (200, {}, b"{}")
    api.routes[("GET", "/x")] = (status, {"Location": f"{elsewhere.base}/stolen"}, b"")

    error = raised(lambda: github.http_fetch(api.base, "tok")("GET", "/x", None))

    assert isinstance(error, github.FetchError)
    assert elsewhere.requests == []
    assert len(api.requests) == 1


@pytest.mark.parametrize("path", ["@{other}/x", "x", ".evil.test/x", "{other_base}/x", "?x"])
def test_a_path_never_moves_the_request_to_another_host(api, elsewhere, path):
    elsewhere.routes[("GET", "/x")] = (200, {}, b"{}")
    other = elsewhere.base.removeprefix("http://")
    path = path.format(other=other, other_base=elsewhere.base)

    error = raised(lambda: github.http_fetch(api.base, "tok")("GET", path, None))

    assert isinstance(error, github.FetchError)
    assert elsewhere.requests == []
    assert api.requests == []


@pytest.mark.parametrize("body", [b"not json", b"{", b"<html>"])
def test_a_body_that_is_not_json_is_an_error(api, body):
    api.routes[("GET", "/x")] = (200, {}, body)

    assert isinstance(raised(lambda: github.http_fetch(api.base, "tok")("GET", "/x", None)), github.FetchError)


class Opener:
    """An opener that raises ``error`` and records the timeout it was given."""

    def __init__(self, error):
        self.error = error
        self.timeouts: list = []

    def open(self, request, timeout=None):
        self.timeouts.append(timeout)
        raise self.error


@pytest.mark.parametrize(
    "error",
    [TimeoutError("timed out"), urllib.error.URLError(ConnectionRefusedError()), ConnectionResetError(), OSError(),
     http.client.BadStatusLine("garbage")],
    ids=["timeout", "refused", "reset", "oserror", "bad-status-line"],
)
def test_timeouts_and_connection_errors_are_errors(error):
    opener = Opener(error)

    failure = raised(lambda: github.http_fetch("https://api.github.com", "tok", opener=opener)("GET", "/x", None))

    assert isinstance(failure, github.FetchError)
    assert opener.timeouts == [30]


class TruncatedResponse:
    """A 200 answer whose body ends before its Content-Length."""

    status = 200

    def read(self, size=-1):
        raise http.client.IncompleteRead(b'{"number": 1', 88)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Answering:
    def __init__(self, response):
        self.response = response

    def open(self, request, timeout=None):
        return self.response


def test_a_truncated_body_is_an_error():
    fetch = github.http_fetch("https://api.github.com", "tok", opener=Answering(TruncatedResponse()))

    assert isinstance(raised(lambda: fetch("GET", "/x", None)), github.FetchError)
