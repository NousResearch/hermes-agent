"""ComfyUI transport keeps credentials and submission bodies on the configured origin.

A redirect that changes scheme, host or port leaves that origin: the next hop must not carry
the API key, Authorization or Cookie headers, and a submission body (which can hold the
partner key) must not be re-sent there by a 307/308.
"""

import http.server
import importlib
import json
import sys
import threading
from pathlib import Path

import pytest

SENSITIVE = {"x-api-key", "authorization", "cookie"}
CREDENTIALS = {"X-API-Key": "tok-TEST", "Authorization": "Bearer tok-TEST", "Cookie": "s=tok-TEST"}


@pytest.fixture
def common_mod(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "optional-skills/creative/comfyui/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    for name in ("_common", "run_workflow", "extract_schema"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    for key in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(key, raising=False)
    common = importlib.import_module("_common")
    runner = importlib.import_module("run_workflow")
    monkeypatch.setattr(common, "_sleep_backoff", lambda *a, **k: None)
    yield common, runner
    for name in ("_common", "run_workflow", "extract_schema"):
        sys.modules.pop(name, None)


def _serve(routes, seen):
    """Loopback server: records (method, path, headers, body); routes map path -> (status, location)."""

    class Handler(http.server.BaseHTTPRequestHandler):
        timeout = 5

        def _answer(self):
            length = int(self.headers.get("Content-Length", 0) or 0)
            body = self.rfile.read(length) if length else b""
            seen.append((self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            status, location = routes.get(self.path, (200, None))
            reply = b'{"prompt_id": "ok"}'
            self.send_response(status)
            if location:
                self.send_header("Location", location)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        do_GET = do_POST = _answer

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture
def two_origins():
    """Same host, two ports: `source` redirects, `other` is a different origin."""
    source_seen, other_seen, source_routes = [], [], {}
    other, other_url = _serve({}, other_seen)
    source, source_url = _serve(source_routes, source_seen)
    yield source_url, source_routes, source_seen, other_url, other_seen
    for server in (source, other):
        server.shutdown()
        server.server_close()


def _select(common, monkeypatch, client):
    if client == "stdlib":
        monkeypatch.setattr(common, "HAS_REQUESTS", False)
    elif not common.HAS_REQUESTS:
        pytest.skip("requests is not installed")


@pytest.mark.parametrize("client", ["requests", "stdlib"])
def test_redirect_to_another_port_drops_credentials(common_mod, monkeypatch, two_origins, client):
    common, _runner = common_mod
    _select(common, monkeypatch, client)
    source_url, routes, _source_seen, other_url, other_seen = two_origins
    routes["/api/view"] = (302, f"{other_url}/file")

    result = common.http_get(f"{source_url}/api/view", headers=dict(CREDENTIALS), timeout=5)

    assert result.status == 200
    assert [(m, p) for m, p, _h, _b in other_seen] == [("GET", "/file")]
    assert SENSITIVE.isdisjoint(other_seen[0][2])


@pytest.mark.parametrize("client", ["requests", "stdlib"])
@pytest.mark.parametrize("code", [302, 307, 308])
def test_same_origin_redirect_keeps_api_key(common_mod, monkeypatch, two_origins, client, code):
    common, _runner = common_mod
    _select(common, monkeypatch, client)
    source_url, routes, source_seen, _other_url, _other_seen = two_origins
    routes["/api/view"] = (code, "/file")

    result = common.http_get(f"{source_url}/api/view", headers={"X-API-Key": "tok-TEST"}, timeout=5)

    assert result.status == 200
    assert [p for _m, p, _h, _b in source_seen] == ["/api/view", "/file"]
    assert source_seen[1][2].get("x-api-key") == "tok-TEST"


@pytest.mark.parametrize("old,new", [
    ("https://cloud.comfy.org/api/view", "http://cloud.comfy.org/file"),
    ("https://cloud.comfy.org:8443/api/view", "http://cloud.comfy.org:8443/file"),
])
def test_scheme_change_drops_credentials(common_mod, old, new):
    """https -> http on the same hostname (and port) is a different origin."""
    common, _runner = common_mod
    if not common.HAS_REQUESTS:
        pytest.skip("requests is not installed")
    import requests

    session = common._StripSensitiveOnRedirectSession()
    nxt = requests.PreparedRequest()
    nxt.prepare(method="GET", url=new, headers=dict(CREDENTIALS))
    resp = requests.Response()
    orig = requests.PreparedRequest()
    orig.prepare(method="GET", url=old, headers={})
    resp.request = orig

    session.rebuild_auth(nxt, resp)

    assert SENSITIVE.isdisjoint(k.lower() for k in nxt.headers)


@pytest.mark.parametrize("client", ["requests", "stdlib"])
@pytest.mark.parametrize("code", [307, 308])
def test_submission_body_is_not_resent_to_another_origin(common_mod, monkeypatch, two_origins,
                                                         client, code):
    common, runner = common_mod
    _select(common, monkeypatch, client)
    source_url, routes, source_seen, other_url, other_seen = two_origins
    routes["/prompt"] = (code, f"{other_url}/prompt")
    comfy = runner.ComfyRunner(host=source_url, client_id="c", partner_key="tok-TEST")

    result = comfy.submit({"1": {"class_type": "Example", "inputs": {}}})

    assert result["_http_error"] == code
    assert other_seen == []
    assert len(source_seen) == 1
    assert json.loads(source_seen[0][3])["extra_data"] == {"api_key_comfy_org": "tok-TEST"}


@pytest.mark.parametrize("code", [307, 308])
def test_same_origin_307_still_resends_submission(common_mod, monkeypatch, two_origins, code):
    common, runner = common_mod
    _select(common, monkeypatch, "requests")
    source_url, routes, source_seen, _other_url, _other_seen = two_origins
    routes["/prompt"] = (code, "/api/prompt")
    comfy = runner.ComfyRunner(host=source_url, client_id="c", partner_key="tok-TEST")

    result = comfy.submit({"1": {"class_type": "Example", "inputs": {}}})

    assert result == {"prompt_id": "ok"}
    assert [(m, p) for m, p, _h, _b in source_seen] == [("POST", "/prompt"), ("POST", "/api/prompt")]
    assert source_seen[0][3] == source_seen[1][3]


@pytest.mark.parametrize("code", [307, 308])
@pytest.mark.parametrize("location", ["http://[invalid", "/bad-\xff"])
@pytest.mark.parametrize("client", ["requests", "stdlib"])
def test_malformed_redirect_returns_submission_status(common_mod, monkeypatch, two_origins,
                                                       code, location, client):
    common, runner = common_mod
    _select(common, monkeypatch, client)
    source_url, routes, seen, _, _ = two_origins
    routes["/prompt"] = (code, location)
    comfy = runner.ComfyRunner(host=source_url, client_id="c")

    assert comfy.submit({"1": {"class_type": "Example", "inputs": {}}})["_http_error"] == code
    assert len(seen) == 1


@pytest.mark.parametrize("scheme,default", [("http", 80), ("https", 443)])
@pytest.mark.parametrize("code", [307, 308])
def test_submission_redirect_distinguishes_zero_from_default(common_mod, monkeypatch, scheme, default, code):
    common, runner = common_mod
    _select(common, monkeypatch, "requests")
    import requests

    host = f"{scheme}://example.org"
    seen = []

    def send(self, request, **kwargs):
        seen.append(request.url)
        response = requests.Response()
        response.request = request
        response.url = request.url
        response.status_code = code if len(seen) <= 2 else 200
        response._content = b'{"prompt_id": "ok"}'
        port = default if len(seen) == 1 else 0
        response.headers["Location"] = f"{host}:{port}/next"
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    comfy = runner.ComfyRunner(host=host, client_id="c")
    result = comfy.submit({"1": {"class_type": "Example", "inputs": {}}})
    assert seen == [f"{host}/prompt", f"{host}:{default}/next"]
    assert result["_http_error"] == code
