"""Which Nous Portal / inference requests go through an environment proxy.

The shared client (``auth_nous._nous_http_client``) dials a plaintext loopback Portal directly, so
a refresh token or bearer never reaches a proxy in clear text. Every other origin keeps the
environment's proxy: HTTPS (tunnelled) and an operator's remote plaintext endpoint. Driven through
a real caller of that client (the inference model listing); a loopback server records what the
proxy receives, and no request leaves the machine.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from hermes_cli.auth_nous import fetch_nous_models

MODELS = json.dumps({"data": [{"id": "nous/test-model"}]}).encode()


def test_auth_import_without_httpx_for_plugin_publication():
    subprocess.run(
        [sys.executable, "-I", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); sys.modules['httpx'] = None; import hermes_cli.auth",
         str(Path(__file__).resolve().parents[2])],
        check=True,
    )


class _Recorder:
    """A loopback HTTP server: as an endpoint it answers the model list, as a proxy it records the
    absolute-form request (and answers it) or the CONNECT tunnel request (and refuses it)."""

    def __init__(self):
        self.seen: list[dict] = []
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                recorder.seen.append({"method": "GET", "target": self.path, "headers": dict(self.headers)})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(MODELS)

            def do_CONNECT(self):
                recorder.seen.append({"method": "CONNECT", "target": self.path, "headers": dict(self.headers)})
                self.send_response(403)
                self.end_headers()

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def proxy(monkeypatch):
    recorder = _Recorder()
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{recorder.port}")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "")
    yield recorder
    recorder.close()


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_plaintext_loopback_endpoint_is_dialed_directly(proxy, host):
    endpoint = _Recorder()
    try:
        models = fetch_nous_models(inference_base_url=f"http://{host}:{endpoint.port}/v1", api_key="bearer-x")
    finally:
        endpoint.close()
    assert models == ["nous/test-model"]
    assert proxy.seen == []
    assert endpoint.seen[0]["target"] == "/v1/models"
    assert endpoint.seen[0]["headers"]["Authorization"] == "Bearer bearer-x"


def test_remote_plaintext_endpoint_keeps_the_environment_proxy(proxy):
    """An operator's plaintext staging/inference endpoint may only be reachable through the proxy."""
    models = fetch_nous_models(inference_base_url="http://inference.example.test/v1", api_key="bearer-x")
    assert models == ["nous/test-model"]
    assert [(seen["method"], seen["target"]) for seen in proxy.seen] == [
        ("GET", "http://inference.example.test/v1/models")]


def test_remote_https_endpoint_is_tunnelled_through_the_environment_proxy(proxy):
    with pytest.raises(httpx.ProxyError):
        fetch_nous_models(inference_base_url="https://inference.example.test/v1", api_key="bearer-x")
    assert [(seen["method"], seen["target"]) for seen in proxy.seen] == [
        ("CONNECT", "inference.example.test:443")]
    assert "bearer-x" not in json.dumps(proxy.seen[0]["headers"])


def test_nous_http_client_supports_function_monkeypatch_of_httpx_client(monkeypatch):
    real_client = httpx.Client
    called = []

    def fake_client(*args, **kwargs):
        called.append(True)
        kwargs["transport"] = httpx.MockTransport(lambda req: httpx.Response(200, content=MODELS))
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", fake_client)
    models = fetch_nous_models(inference_base_url="https://inference.example.test/v1", api_key="bearer-x")
    assert models == ["nous/test-model"]
    assert called == [True]
