"""canvas_api pagination must not leak the bearer token to a foreign origin.

`_paginated_get` follows the Canvas `Link: <...>; rel="next"` header; it must
only follow a `next` URL that stays on the configured Canvas origin, or a
compromised/misconfigured base could hand the personal access token to an
attacker host.
"""

import http.server
import importlib
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def canvas_api(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "optional-skills/productivity/canvas/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.delitem(sys.modules, "canvas_api", raising=False)
    for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    module = importlib.import_module("canvas_api")
    monkeypatch.setattr(module, "CANVAS_BASE_URL", "https://canvas.example.edu")
    monkeypatch.setattr(module, "CANVAS_API_TOKEN", "tok-TEST")
    yield module
    sys.modules.pop("canvas_api", None)


def _resp(items, link=""):
    headers = {"Link": link} if link else {}
    return SimpleNamespace(raise_for_status=lambda: None, json=lambda: items, headers=headers)


def _two_pages(canvas_api, monkeypatch, next_url):
    """Run a paginated fetch whose first page names ``next_url``; return (requested urls, items)."""
    calls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        calls.append(url)
        if len(calls) == 1:
            return _resp([{"id": 1}], f'<{next_url}>; rel="next"')
        return _resp([{"id": 2}])

    monkeypatch.setattr(canvas_api.requests, "get", fake_get)
    return calls, canvas_api._paginated_get("https://canvas.example.edu/api/v1/courses")


def test_paginated_get_does_not_follow_a_cross_origin_next(canvas_api, monkeypatch):
    calls, result = _two_pages(canvas_api, monkeypatch, "https://evil.example.com/api/v1/courses?page=2")

    assert calls == ["https://canvas.example.edu/api/v1/courses"]
    assert result == [{"id": 1}]


def test_paginated_get_follows_a_same_origin_next(canvas_api, monkeypatch):
    calls, result = _two_pages(canvas_api, monkeypatch, "https://canvas.example.edu/api/v1/courses?page=2")

    assert calls == [
        "https://canvas.example.edu/api/v1/courses",
        "https://canvas.example.edu/api/v1/courses?page=2",
    ]
    assert result == [{"id": 1}, {"id": 2}]


@pytest.mark.parametrize("next_url", [
    "https://CANVAS.example.edu/api/v1/courses?page=2",
    "https://canvas.example.edu:443/api/v1/courses?page=2",
])
def test_other_spellings_of_the_configured_origin_still_page(canvas_api, monkeypatch, next_url):
    calls, result = _two_pages(canvas_api, monkeypatch, next_url)

    assert calls[1:] == [next_url]
    assert result == [{"id": 1}, {"id": 2}]


@pytest.mark.parametrize("next_url", [
    "http://canvas.example.edu/api/v1/courses?page=2",
    "https://canvas.example.edu:8443/api/v1/courses?page=2",
    "https://canvas.example.edu@other.example.com/api/v1/courses?page=2",
    "https://canvas.example.edu.other.example.com/api/v1/courses?page=2",
    "https://canvas.example.edu:notaport/api/v1/courses?page=2",
    "//other.example.com/api/v1/courses?page=2",
])
def test_another_scheme_port_or_host_is_not_followed(canvas_api, monkeypatch, next_url):
    calls, result = _two_pages(canvas_api, monkeypatch, next_url)

    assert calls == ["https://canvas.example.edu/api/v1/courses"]
    assert result == [{"id": 1}]


def _serve(handler_body, seen):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            handler_body(self)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _json(handler, items, link=None):
    body = json.dumps(items).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    if link:
        handler.send_header("Link", link)
    handler.end_headers()
    handler.wfile.write(body)


def test_list_courses_keeps_the_token_on_the_configured_server(canvas_api, monkeypatch, capsys):
    """The real command against two loopback servers: the configured one pages to itself
    and then names the other one, which must never be contacted."""
    canvas_seen, other_seen = [], []
    other = _serve(lambda h: _json(h, [{"id": 3, "name": "elsewhere"}]), other_seen)

    def canvas_body(handler):
        if "page=2" in handler.path:
            link = f'<http://127.0.0.1:{other.server_address[1]}/api/v1/courses?page=3>; rel="next"'
            _json(handler, [{"id": 2, "name": "two"}], link)
        else:
            link = f'<http://127.0.0.1:{canvas.server_address[1]}/api/v1/courses?page=2>; rel="next"'
            _json(handler, [{"id": 1, "name": "one"}], link)

    canvas = _serve(canvas_body, canvas_seen)
    try:
        monkeypatch.setattr(canvas_api, "CANVAS_BASE_URL", f"http://127.0.0.1:{canvas.server_address[1]}")
        canvas_api.list_courses(SimpleNamespace(per_page=1, enrollment_state=""))
    finally:
        canvas.shutdown()
        other.shutdown()
        canvas.server_close()
        other.server_close()

    out, err = capsys.readouterr()
    assert [course["id"] for course in json.loads(out)] == [1, 2]
    assert [auth for _path, auth in canvas_seen] == ["Bearer tok-TEST"] * 2
    assert other_seen == []
    assert "Results are incomplete" in err
    assert f"http://127.0.0.1:{other.server_address[1]}," in err and "tok-TEST" not in err
