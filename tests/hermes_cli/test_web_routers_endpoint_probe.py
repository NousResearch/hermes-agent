"""Endpoint-probe contract for the Desktop local/custom endpoint validators (#63472).

httpx honours ``HTTP(S)_PROXY`` (and the Windows system proxy) but never the proxy bypass list,
so a system proxy answered ``127.0.0.1`` probes with its own error page. The GUI then reported
"advertised no models" for a llama.cpp server the CLI (urllib, honours the bypass) saw fine.
"""

from __future__ import annotations

import asyncio

import pytest


@pytest.mark.parametrize(
    "url, trusts_env",
    [
        ("http://127.0.0.1:8080/v1/models", False),
        ("http://localhost:11434/v1/models", False),
        ("http://192.168.1.20:8000/v1/models", False),
        ("https://api.example.com/v1/models", True),
    ],
)
def test_local_endpoint_probes_bypass_env_proxy(url, trusts_env, monkeypatch):
    from hermes_cli.web_routers.config_env import _endpoint_probe_client

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    client = _endpoint_probe_client(url, 1.0)
    assert client.trust_env is trusts_env


def test_openai_base_url_probe_names_the_http_status_instead_of_no_models(monkeypatch):
    """A reachable endpoint answering non-2xx with no model list is a failure the user can act on,
    not an empty catalog the GUI turns into 'start a model on that endpoint'."""
    import hermes_cli.web_routers.config_env as mod
    from hermes_cli.web_models import EnvVarUpdate

    class _Resp:
        status_code = 502
        is_success = False

        def json(self):
            return {"error": "proxy upstream unavailable"}

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **k):
            return _Resp()

    monkeypatch.setattr(mod, "_endpoint_probe_client", lambda url, timeout: _Client())
    monkeypatch.setattr(mod, "_require_token", lambda request: None)

    body = EnvVarUpdate(key="OPENAI_BASE_URL", value="http://127.0.0.1:8080/v1", api_key="")
    out = asyncio.run(mod.validate_provider_credential(body, request=None))  # type: ignore[arg-type]

    assert out["ok"] is False and out["reachable"] is True
    assert "HTTP 502" in out["message"]


@pytest.mark.parametrize("route", ["/api/providers/validate", "/api/providers/custom-endpoints/validate"])
def test_bare_root_probe_resolves_to_the_v1_base_that_served_models(route, monkeypatch):
    """A custom endpoint typed without ``/v1`` (#65488): the probe must fall through to
    ``{base}/v1/models`` AND report that base as ``resolved_base_url`` so the Desktop persists a URL
    the runtime can POST ``/chat/completions`` to — detection green + every chat 404 is the bug."""
    import hermes_cli.web_routers.config_env as mod
    from hermes_cli.web_models import CustomEndpointUpdate, EnvVarUpdate

    class _Resp:
        def __init__(self, status):
            self.status_code, self.is_success = status, status == 200

        def json(self):
            return {"data": [{"id": "local-model"}]} if self.is_success else {"error": "Unexpected endpoint"}

    seen = []

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, *a, **k):
            seen.append(url)
            return _Resp(200 if url.endswith("/v1/models") else 404)

    monkeypatch.setattr(mod, "_endpoint_probe_client", lambda url, timeout: _Client())
    monkeypatch.setattr(mod, "_require_token", lambda request: None)
    if route == "/api/providers/validate":
        body = EnvVarUpdate(key="OPENAI_BASE_URL", value="http://127.0.0.1:39080/", api_key="")
        data = asyncio.run(mod.validate_provider_credential(body, request=None))
    else:
        body = CustomEndpointUpdate(id="", name="local", base_url="http://127.0.0.1:39080/", api_key="", model="")
        data = asyncio.run(mod.validate_custom_endpoint(body))

    assert seen == ["http://127.0.0.1:39080/models", "http://127.0.0.1:39080/v1/models"]
    assert data["ok"] is True and data["models"] == ["local-model"]
    assert data["resolved_base_url"] == "http://127.0.0.1:39080/v1"


@pytest.mark.parametrize("route", ["/api/providers/validate", "/api/providers/custom-endpoints/validate"])
def test_bare_root_probe_reports_the_v1_key_rejection_not_the_root_404(route, monkeypatch):
    """Server lives at ``/v1`` and wants a key: typed root 404s, ``/v1/models`` answers 401. The
    verdict must be the key rejection from the candidate that produced it, not the first 404."""
    import hermes_cli.web_routers.config_env as mod
    from hermes_cli.web_models import CustomEndpointUpdate, EnvVarUpdate

    class _Resp:
        def __init__(self, status):
            self.status_code, self.is_success = status, False

        def json(self):
            return {"error": "unauthorized"}

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, *a, **k):
            return _Resp(401 if url.endswith("/v1/models") else 404)

    monkeypatch.setattr(mod, "_endpoint_probe_client", lambda url, timeout: _Client())
    monkeypatch.setattr(mod, "_require_token", lambda request: None)
    if route == "/api/providers/validate":
        body = EnvVarUpdate(key="OPENAI_BASE_URL", value="http://127.0.0.1:39080", api_key="k")
        data = asyncio.run(mod.validate_provider_credential(body, request=None))
        assert "401" in data["message"]
    else:
        body = CustomEndpointUpdate(id="", name="local", base_url="http://127.0.0.1:39080", api_key="k", model="")
        data = asyncio.run(mod.validate_custom_endpoint(body))
    assert data["ok"] is False and data["reachable"] is True
    assert "404" not in data["message"]


def _models_probe_host(monkeypatch, content_type, body):
    """A custom-endpoint ``/models`` probe answering 200 with the given body/content type.
    The transport POST answers 200 too — an SPA catch-all serves every route, so the
    transport probe alone cannot catch it."""
    import hermes_cli.web_routers.config_env as mod

    class _Resp:
        status_code = 200
        is_success = True
        headers = {"content-type": content_type}

        def json(self):
            if isinstance(body, str):
                raise ValueError("Expecting value: not JSON")
            return body

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, *a, **k):
            return _Resp()

        async def post(self, url, *a, **k):
            return _Resp()

    monkeypatch.setattr(mod, "_endpoint_probe_client", lambda url, timeout: _Client())


@pytest.mark.parametrize(
    "name, content_type, body, needle",
    [
        ("spa_html", "text/html", "<html><body><div id=root></div></body></html>", "text/html"),
        ("non_json_body", "text/plain", "OK", "instead of a JSON model list"),
        ("empty_model_list", "application/json", {"data": []}, "advertised no models"),
    ],
)
def test_custom_endpoint_probe_warns_when_no_models_parse(name, content_type, body, needle, monkeypatch):
    """A 200 ``/models`` answer is only a pass when it is JSON with a usable model list: an SPA
    catch-all (200 + HTML), a non-JSON body, or an empty list must be ``ok:false`` with a
    message naming the cause, not a green check (#83128)."""
    import hermes_cli.web_routers.config_env as mod
    from hermes_cli.web_models import CustomEndpointUpdate

    _models_probe_host(monkeypatch, content_type, body)
    req = CustomEndpointUpdate(id="", name="x", base_url="https://spa.example.com/v1",
                               api_key="", model="")
    data = asyncio.run(mod.validate_custom_endpoint(req))

    assert data["ok"] is False, name
    assert data["reachable"] is True, name  # warning, not a hard block: Save stays possible
    assert needle in data["message"], (name, data["message"])
    assert "https://spa.example.com/v1" in data["message"], name
    assert data["models"] == [], name


def test_custom_endpoint_probe_passes_on_a_json_models_reply(monkeypatch):
    """A genuine OpenAI-compatible reply (200, JSON, ``{"data": [...]}``) still passes — the
    no-models guard classifies only empty/unparseable answers, never honest ones."""
    import hermes_cli.web_routers.config_env as mod
    from hermes_cli.web_models import CustomEndpointUpdate

    _models_probe_host(monkeypatch, "application/json",
                       {"data": [{"id": "gpt-4o"}, {"id": "gpt-4o-mini"}], "object": "list"})
    req = CustomEndpointUpdate(id="", name="x", base_url="https://api.example.com/v1",
                               api_key="", model="")
    data = asyncio.run(mod.validate_custom_endpoint(req))

    assert data["ok"] is True and data["reachable"] is True
    assert data["models"] == ["gpt-4o", "gpt-4o-mini"]
    assert data["message"] == ""


@pytest.mark.parametrize("route", ["/api/providers/validate", "/api/providers/custom-endpoints/validate"])
def test_v1_auth_rejection_is_not_overwritten_by_root_spa_html(route, monkeypatch):
    """When ``/v1/models`` rejects the key (401) and stripping ``/v1`` hits an SPA catch-all
    (200 ``text/html``), the probe must report the 401 key rejection rather than claiming the
    URL is an SPA catch-all."""
    import hermes_cli.web_routers.config_env as mod
    from hermes_cli.web_models import CustomEndpointUpdate, EnvVarUpdate

    class _Resp:
        def __init__(self, status, content_type, body):
            self.status_code = status
            self.is_success = 200 <= status < 300
            self.headers = {"content-type": content_type}
            self._body = body

        def json(self):
            if isinstance(self._body, str):
                raise ValueError("not JSON")
            return self._body

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, *a, **k):
            if url.endswith("/v1/models"):
                return _Resp(401, "application/json", {"error": "Invalid token"})
            return _Resp(200, "text/html", "<html><body><div id=root></div></body></html>")

    monkeypatch.setattr(mod, "_endpoint_probe_client", lambda url, timeout: _Client())
    monkeypatch.setattr(mod, "_require_token", lambda request: None)
    if route == "/api/providers/validate":
        body = EnvVarUpdate(key="OPENAI_BASE_URL", value="http://127.0.0.1:12168/v1", api_key="")
        data = asyncio.run(mod.validate_provider_credential(body, request=None))  # type: ignore[arg-type]
        assert "401" in data["message"]
    else:
        body = CustomEndpointUpdate(id="", name="myapi", base_url="http://127.0.0.1:12168/v1", api_key="", model="")
        data = asyncio.run(mod.validate_custom_endpoint(body))
        assert "none was sent" in data["message"]
    assert data["ok"] is False and data["reachable"] is True
    assert "text/html" not in data["message"]


@pytest.mark.parametrize("route", ["/api/providers/validate", "/api/providers/custom-endpoints/validate"])
def test_root_spa_html_falls_through_to_v1_models(route, monkeypatch):
    """A bare root URL on a gateway with an SPA frontend answers 200 ``text/html`` on ``/models``;
    the probe must still try ``/v1/models`` and resolve to the ``/v1`` base when it serves models."""
    import hermes_cli.web_routers.config_env as mod
    from hermes_cli.web_models import CustomEndpointUpdate, EnvVarUpdate

    class _Resp:
        def __init__(self, status, content_type, body):
            self.status_code = status
            self.is_success = 200 <= status < 300
            self.headers = {"content-type": content_type}
            self._body = body

        def json(self):
            if isinstance(self._body, str):
                raise ValueError("not JSON")
            return self._body

    seen = []

    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, *a, **k):
            seen.append(url)
            if url.endswith("/v1/models"):
                return _Resp(200, "application/json", {"data": [{"id": "gemini-3.8-flash"}]})
            return _Resp(200, "text/html", "<html><body><div id=root></div></body></html>")

        async def post(self, url, *a, **k):
            return _Resp(200, "application/json", {"choices": []})

    monkeypatch.setattr(mod, "_endpoint_probe_client", lambda url, timeout: _Client())
    monkeypatch.setattr(mod, "_require_token", lambda request: None)
    if route == "/api/providers/validate":
        body = EnvVarUpdate(key="OPENAI_BASE_URL", value="http://127.0.0.1:12168", api_key="sk-test")
        data = asyncio.run(mod.validate_provider_credential(body, request=None))  # type: ignore[arg-type]
    else:
        body = CustomEndpointUpdate(id="", name="myapi", base_url="http://127.0.0.1:12168", api_key="sk-test", model="")
        data = asyncio.run(mod.validate_custom_endpoint(body))

    assert seen == ["http://127.0.0.1:12168/models", "http://127.0.0.1:12168/v1/models"]
    assert data["ok"] is True and data["models"] == ["gemini-3.8-flash"]
    assert data["resolved_base_url"] == "http://127.0.0.1:12168/v1"


@pytest.mark.parametrize("alternate", [401, 403, 405, 500, None], ids=lambda s: str(s or "unreachable"))
@pytest.mark.parametrize("body, requests", [("OK", 2), ("<html></html>", 2), ({"data": []}, 1)], ids=["text", "html", "empty_list"])
def test_onboarding_keeps_a_reachable_url_when_only_the_alternate_path_fails(body, requests, alternate, monkeypatch):
    """Onboarding checks that the server answers and then asks for a model name, so an error from the
    path the user did not type must not reject the URL they did. A listless JSON answer needs no second try."""
    import httpx

    import hermes_cli.web_routers.config_env as mod
    from hermes_cli.web_models import EnvVarUpdate

    seen = []

    def answer(request):
        seen.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=body) if isinstance(body, dict) else httpx.Response(200, text=body)
        if alternate is None:
            raise httpx.ConnectTimeout("hung", request=request)
        return httpx.Response(alternate, json={"error": "no"})

    monkeypatch.setattr(mod, "_endpoint_probe_client",
                        lambda url, timeout: httpx.AsyncClient(transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(mod, "_require_token", lambda request: None)
    data = asyncio.run(mod.validate_provider_credential(
        EnvVarUpdate(key="OPENAI_BASE_URL", value="http://127.0.0.1:8080/v1", api_key=""), request=None))  # type: ignore[arg-type]

    assert (data["ok"], data["models"], data["resolved_base_url"]) == (True, [], "http://127.0.0.1:8080/v1")
    assert len(seen) == requests


@pytest.mark.parametrize("typed", [405, 500])
def test_onboarding_still_accepts_a_server_that_only_answers_on_the_alternate_path(typed, monkeypatch):
    import httpx

    import hermes_cli.web_routers.config_env as mod
    from hermes_cli.web_models import EnvVarUpdate

    monkeypatch.setattr(mod, "_endpoint_probe_client", lambda url, timeout: httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(typed if request.url.path == "/v1/models" else 200, text="OK"))))
    monkeypatch.setattr(mod, "_require_token", lambda request: None)
    data = asyncio.run(mod.validate_provider_credential(
        EnvVarUpdate(key="OPENAI_BASE_URL", value="http://127.0.0.1:8080/v1", api_key=""), request=None))  # type: ignore[arg-type]
    assert data["ok"] is True


@pytest.fixture
def model_server():
    """A real loopback server that lists one model and records every request it receives."""
    import http.server
    import json
    import threading

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.seen.append(self.path)
            body = json.dumps({"data": [{"id": "local-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.seen = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


@pytest.mark.parametrize("metadata_here", [True, False])
@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"], ids=["address", "name"])
@pytest.mark.parametrize("route", ["/api/providers/validate", "/api/providers/custom-endpoints/validate"])
def test_probe_sends_nothing_to_a_cloud_metadata_service(route, host, metadata_here, model_server, monkeypatch):
    """The loopback server stands in for the metadata service, typed as an address or as a name that
    only turns out to lead there on connecting. Any other local server still answers the probe."""
    import ipaddress

    import hermes_cli.web_routers.config_env as mod
    from hermes_cli.web_models import CustomEndpointUpdate, EnvVarUpdate
    from utils import url_safety

    if metadata_here:
        monkeypatch.setattr(url_safety, "_ALWAYS_BLOCKED_IPS", frozenset({ipaddress.ip_address("127.0.0.1")}))
    monkeypatch.setattr(mod, "_require_token", lambda request: None)
    url = f"http://{host}:{model_server.server_address[1]}/v1"
    if route == "/api/providers/validate":
        body = EnvVarUpdate(key="OPENAI_BASE_URL", value=url, api_key="tok-TEST")
        data = asyncio.run(mod.validate_provider_credential(body, request=None))
    else:
        body = CustomEndpointUpdate(id="", name="local", base_url=url, api_key="tok-TEST", model="")
        data = asyncio.run(mod.validate_custom_endpoint(body))

    if metadata_here:
        assert (data["ok"], data["reachable"], model_server.seen) == (False, False, [])
    else:
        assert (data["ok"], data["models"], model_server.seen[0]) == (True, ["local-model"], "/v1/models")


@pytest.mark.parametrize("host", [
    "metadata.google.internal", "169.254.43518", "169.254.169%2e254", "%31%36%39.254.169.254"])
def test_probe_does_not_ask_a_proxy_for_a_metadata_host(host, model_server, monkeypatch):
    """Behind a proxy the connection leads to the proxy, so the host as typed has to be refused."""
    import hermes_cli.web_routers.config_env as mod

    for name in ("NO_PROXY", "no_proxy", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{model_server.server_address[1]}")
    _, resp = asyncio.run(mod._probe_openai_compatible_models(f"http://{host}/v1", None))
    assert resp is None and model_server.seen == []
    _, resp = asyncio.run(mod._probe_openai_compatible_models("http://models.example.com/v1", None))
    assert resp.status_code == 200 and model_server.seen == ["http://models.example.com/v1/models"]


def test_refused_connection_is_closed():
    """The HTTP pool does not own the connection yet when it is refused, so nothing else closes it."""
    import httpx

    from hermes_cli.web_routers.config_env import _refuse_metadata_service

    class _Stream:
        closed = False

        def get_extra_info(self, name):
            return ("169.254.169.254", 80) if name == "server_addr" else None

        async def aclose(self):
            self.closed = True

    async def connect(stream):
        request = httpx.Request("GET", "http://models.example.com/v1/models")
        await _refuse_metadata_service(request)
        await request.extensions["trace"]("connection.connect_tcp.complete", {"return_value": stream})

    stream = _Stream()
    with pytest.raises(httpx.ConnectError):
        asyncio.run(connect(stream))
    assert stream.closed
