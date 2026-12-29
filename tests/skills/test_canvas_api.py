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
import requests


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


def _wire(monkeypatch, answer, settings=None):
    """Replace the network below ``requests``: URLs are prepared and redirects handled for real.

    ``answer(url)`` returns (status, items, headers). Returns the list of (url, Authorization)
    pairs that would have gone out, in order; ``settings`` collects how each was to be sent."""
    sent = []

    def send(self, request, **kwargs):
        sent.append((request.url, request.headers.get("Authorization")))
        if settings is not None:
            settings.append(kwargs)
        status, items, headers = answer(request.url)
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(items).encode()
        response.headers.update(headers)
        response.url = request.url
        response.request = request
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    return sent


def _two_pages(canvas_api, monkeypatch, next_url, base="https://canvas.example.edu"):
    """Run a paginated fetch whose first page names ``next_url``; return (requested urls, items)."""
    monkeypatch.setattr(canvas_api, "CANVAS_BASE_URL", base)
    pages = iter([(200, [{"id": 1}], {"Link": f'<{next_url}>; rel="next"'}), (200, [{"id": 2}], {})])
    sent = _wire(monkeypatch, lambda url: next(pages))
    items = canvas_api._paginated_get(f"{base}/api/v1/courses")
    assert {auth for _url, auth in sent} == {"Bearer tok-TEST"}
    return [url for url, _auth in sent], items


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


@pytest.mark.parametrize("base, next_url, requested", [
    (
        "https://canvas.example.edu",
        "https://CANVAS.example.edu/api/v1/courses?page=2",
        "https://canvas.example.edu/api/v1/courses?page=2",
    ),
    (
        "https://canvas.example.edu",
        "https://canvas.example.edu:443/api/v1/courses?page=2",
        "https://canvas.example.edu:443/api/v1/courses?page=2",
    ),
    # requests sends a Unicode name as punycode, so a server that builds its links from the
    # Host header answers in punycode
    (
        "https://bücher.example",
        "https://xn--bcher-kva.example/api/v1/courses?page=2",
        "https://xn--bcher-kva.example/api/v1/courses?page=2",
    ),
    (
        "https://xn--bcher-kva.example",
        "https://bücher.example/api/v1/courses?page=2",
        "https://xn--bcher-kva.example/api/v1/courses?page=2",
    ),
])
def test_other_spellings_of_the_configured_origin_still_page(canvas_api, monkeypatch, base, next_url, requested):
    calls, result = _two_pages(canvas_api, monkeypatch, next_url, base)

    assert calls[1:] == [requested]
    assert result == [{"id": 1}, {"id": 2}]


def test_page_requests_keep_the_environment_settings_and_the_timeout(canvas_api, monkeypatch, tmp_path):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(tmp_path / "ca.pem"))
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    pages = iter([
        (200, [{"id": 1}], {"Link": '<https://canvas.example.edu/api/v1/courses?page=2>; rel="next"'}),
        (200, [{"id": 2}], {}),
    ])
    settings = []
    _wire(monkeypatch, lambda url: next(pages), settings)

    assert canvas_api._paginated_get("https://canvas.example.edu/api/v1/courses") == [{"id": 1}, {"id": 2}]

    assert [(kw["timeout"], kw["proxies"].get("https"), kw["verify"]) for kw in settings] == [
        (30, "http://127.0.0.1:9", str(tmp_path / "ca.pem"))
    ] * 2


@pytest.mark.parametrize("next_url", [
    "http://canvas.example.edu/api/v1/courses?page=2",
    "https://canvas.example.edu:8443/api/v1/courses?page=2",
    "https://canvas....edu@other.example.com/api/v1/courses?page=2",
    "https://canvas.example.edu.other.example.com/api/v1/courses?page=2",
    "https://canvas.example.edu:notaport/api/v1/courses?page=2",
    "//other.example.com/api/v1/courses?page=2",
    # read as canvas.example.edu by urllib.parse, sent to other.example.com by requests
    "https://other.example.com\\@canvas.example.edu/api/v1/courses?page=2",
    "https://[canvas.example.edu/api/v1/courses?page=2",
    "ftp://[canvas.example.edu/api/v1/courses?page=2",
    "ftp://canvas.example.edu/api/v1/courses?page=2",
    "mailto:someone",
    "/api/v1/courses?page=2",
    "",
])
def test_another_scheme_port_or_host_is_not_followed(canvas_api, monkeypatch, capsys, next_url):
    calls, result = _two_pages(canvas_api, monkeypatch, next_url)

    assert calls == ["https://canvas.example.edu/api/v1/courses"]
    assert result == [{"id": 1}]
    err = capsys.readouterr().err
    assert "Results are incomplete" in err and "None" not in err and "://:" not in err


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


@pytest.mark.parametrize("other_link", [
    "http://127.0.0.1:{other}/api/v1/courses?page=3",
    # the text after the backslash names the configured server; the request would go to the other
    "http://127.0.0.1:{other}\\@127.0.0.1:{canvas}/api/v1/courses?page=3",
])
def test_list_courses_keeps_the_token_on_the_configured_server(canvas_api, monkeypatch, capsys, other_link):
    """The real command against two loopback servers: the configured one pages to itself
    and then names the other one, which must never be contacted."""
    canvas_seen, other_seen = [], []
    other = _serve(lambda h: _json(h, [{"id": 3, "name": "elsewhere"}]), other_seen)

    def canvas_body(handler):
        ports = {"other": other.server_address[1], "canvas": canvas.server_address[1]}
        if "page=2" in handler.path:
            _json(handler, [{"id": 2, "name": "two"}], f'<{other_link.format(**ports)}>; rel="next"')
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
