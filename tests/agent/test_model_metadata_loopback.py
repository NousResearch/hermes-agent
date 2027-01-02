"""Real loopback metadata probes, including IPv6-only listeners (#182035)."""

import json
import socket
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from agent import model_metadata as metadata, model_metadata_http
from agent.ollama_served_context import query_ollama_served_context

MODEL = "fixture-loopback-model"
CONTEXT = 65536


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def reply(self, body, status=200):
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self.server.hits.append(self.path)
        if self.server.kind == "llamacpp":
            if self.path.split("?", 1)[0] in ("/v1/props", "/props"):
                return self.reply({"default_generation_settings": {"n_ctx": CONTEXT}, "model_alias": MODEL})
            if self.path in ("/v1/models", "/models"):
                return self.reply({"data": [{"id": MODEL, "owned_by": "llamacpp", "context_length": 131072}]})
            return self.reply({}, 404)
        if self.path == "/api/tags":
            return self.reply({"models": [{"name": MODEL}]})
        if self.path in ("/v1/models", "/models"):
            return self.reply({"data": [{"id": MODEL, "context_length": CONTEXT}]})
        if self.path == "/api/ps":
            return self.reply({"models": [{"name": MODEL, "context_length": CONTEXT}]})
        return self.reply({}, 404)

    def do_POST(self):
        self.server.hits.append(self.path)
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/api/show":
            return self.reply({"parameters": f"num_ctx {CONTEXT}", "model_info": {"llama.context_length": CONTEXT}, "capabilities": ["vision"]})
        return self.reply({}, 404)


class _IPv6Only(ThreadingHTTPServer):
    address_family = socket.AF_INET6

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        super().server_bind()


@contextmanager
def _server(family, kind="ollama"):
    cls, bind = (_IPv6Only, "::1") if family == 6 else (ThreadingHTTPServer, "127.0.0.1")
    try:
        server = cls((bind, 0), _Handler)
    except OSError as exc:
        pytest.skip(f"Loopback listener unavailable: {exc}")
    server.hits = []
    server.kind = kind
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)


@pytest.mark.parametrize(
    "family,host,ipv4_only_dns",
    [
        (6, "localhost", False),
        (6, "[::1]", False),
        (4, "localhost", False),
        (4, "127.0.0.1", False),
        (6, "localhost", True),
    ],
)
def test_localhost_metadata_reaches_the_listening_address_family(family, host, ipv4_only_dns, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1,::1")
    if ipv4_only_dns:
        getaddrinfo = socket.getaddrinfo

        def ipv4_localhost(hostname, *args, **kwargs):
            if hostname in ("localhost", b"localhost"):
                hostname = "127.0.0.1"
            return getaddrinfo(hostname, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", ipv4_localhost)
    with _server(family) as server:
        base_url = f"http://{host}:{server.server_address[1]}/v1"
        # The fixture's reachability must not depend on how localhost resolves.
        literal_host = "[::1]" if family == 6 else "127.0.0.1"
        with httpx.Client(timeout=3, trust_env=False) as client:
            assert client.get(f"http://{literal_host}:{server.server_address[1]}/v1/models").status_code == 200
        server.hits.clear()
        assert metadata.get_model_context_length(MODEL, base_url, provider="custom") == CONTEXT
        assert metadata.detect_local_server_type(base_url) == "ollama"
        assert metadata.fetch_endpoint_model_metadata(base_url, force_refresh=True)[MODEL]["context_length"] == CONTEXT
        assert metadata._query_local_context_length_uncached(MODEL, base_url) == CONTEXT
        assert metadata.query_ollama_num_ctx(MODEL, base_url) == CONTEXT
        assert metadata.query_ollama_supports_vision(MODEL, base_url) is True
        assert query_ollama_served_context(MODEL, base_url) == CONTEXT
        assert "/api/tags" in server.hits and "/api/show" in server.hits and "/api/ps" in server.hits


def test_ipv6_localhost_probe_does_not_cache_success_for_explicit_ipv4(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1,::1")
    with _server(6) as server:
        port = server.server_address[1]
        local = f"http://localhost:{port}/v1"
        ipv4 = f"http://127.0.0.1:{port}/v1"
        assert metadata.detect_local_server_type(local) == "ollama"
        assert metadata.query_ollama_num_ctx(MODEL, local) == CONTEXT
        assert metadata.detect_local_server_type(ipv4) is None
        assert metadata.query_ollama_num_ctx(MODEL, ipv4) is None


def test_llamacpp_props_followup_stays_on_ipv6(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1,::1")
    with _server(6, "llamacpp") as server:
        base_url = f"http://localhost:{server.server_address[1]}/v1"
        assert metadata.detect_local_server_type(base_url) == "llamacpp"
        result = metadata.fetch_endpoint_model_metadata(base_url, force_refresh=True)
        assert result[MODEL]["context_length"] == CONTEXT
        assert metadata._query_local_context_length_uncached(MODEL, base_url) == CONTEXT
        assert "/v1/props" in server.hits


def test_ipv4_http_rejection_is_not_retried_on_another_address():
    calls = []

    def request(url, **kwargs):
        calls.append(url)
        return httpx.Response(401)

    reply = model_metadata_http.LocalhostProbe().request(request, "http://localhost:9000/v1/models")
    assert reply.status_code == 401
    assert calls == ["http://127.0.0.1:9000/v1/models"]


@pytest.mark.parametrize("error_type", [httpx.ConnectTimeout, httpx.ReadTimeout, httpx.ConnectError])
def test_non_refused_errors_do_not_retry(error_type):
    calls = []

    def request(url, **kwargs):
        calls.append(url)
        raise error_type("test failure", request=httpx.Request("GET", url))

    with pytest.raises(error_type):
        model_metadata_http.LocalhostProbe().request(request, "http://localhost:9000/v1/models")
    assert calls == ["http://127.0.0.1:9000/v1/models"]


def test_refused_redirect_target_is_not_retried_on_loopback():
    calls = []

    def request(url, **kwargs):
        calls.append(url)
        raise httpx.ConnectError("refused", request=httpx.Request("GET", "http://127.0.0.1:9001/redirect")) from ConnectionRefusedError()

    with pytest.raises(httpx.ConnectError):
        model_metadata_http.LocalhostProbe().request(request, "http://localhost:9000/v1/models")
    assert calls == ["http://127.0.0.1:9000/v1/models"]
