"""Every model-list request gives up on a reply past the size limit and falls back as on any failed fetch.

The server here never ends its reply: a reader without a limit keeps buffering until the test's own cap
closes the connection, and the server counts what it managed to send.
"""

from __future__ import annotations

import gzip
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from providers import get_provider_profile
from providers.base import ProviderProfile
from utils import response_body

LIMIT = 64 * 1024
SERVER_CAP = 32 * 1024 * 1024  # well past LIMIT plus every socket buffer on the way
MODELS = [{"id": "model-a"}, {"id": "model-b"}]


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.paths.append(self.path)
        if self.path.startswith("/moved"):
            self.send_response(302)
            self.send_header("Location", "/ok/v1/models")
            self._flood()
        elif self.path.startswith("/ok"):
            self._reply(json.dumps({"data": MODELS, "models": [{"name": m["id"]} for m in MODELS]}).encode())
        else:
            self.send_response(200)
            self._flood()

    do_POST = do_GET

    def _reply(self, body: bytes):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _flood(self):
        self.end_headers()
        try:
            self.wfile.write(b'{"data": [{"id": "model-a"}], "pad": "')
            while self.server.sent < SERVER_CAP:
                self.wfile.write(b"x" * 65536)
                self.server.sent += 65536
            self.wfile.write(b'"}')
        except OSError:
            pass  # the client hung up

    def log_message(self, *_args):
        pass


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(response_body, "MAX_JSON_BODY_BYTES", LIMIT)
    for reader in (response_body.read_limited, response_body.read_json_limited):
        monkeypatch.setattr(reader, "__defaults__", (LIMIT,))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.sent, srv.paths = 0, []
    Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _profile(name):
    return lambda base: get_provider_profile(name).fetch_models(api_key="k", base_url=base)


def _pricing(base):
    from hermes_cli.models_pricing import _get_json

    return _get_json(f"{base}/models", {}, 5.0)


def _manifest(base):
    from hermes_cli import model_catalog

    outcome = model_catalog._fetch_manifest(f"{base}/models", 5.0)
    return None if outcome is model_catalog.FAILED else outcome


def _reasoning(base):
    from hermes_cli.models_reasoning_caps import _fetch_reasoning_caps_catalog

    return _fetch_reasoning_caps_catalog(f"{base}/models", 5.0)


def _ollama(base):
    from hermes_cli.models_local import probe_ollama_local_models

    return probe_ollama_local_models(base)


def _lmstudio(base):
    from hermes_cli.models_local import _lmstudio_fetch_raw_models

    return _lmstudio_fetch_raw_models(base_url=base)


def _custom_endpoint(base):
    from hermes_cli.models import probe_api_models

    return probe_api_models("k", base)["models"]


@pytest.mark.parametrize("fetch", [
    lambda base: ProviderProfile(name="t", base_url=base).fetch_models(),
    _profile("anthropic"), _profile("commandcode"), _profile("router"),
    _custom_endpoint, _pricing, _manifest, _reasoning, _ollama, _lmstudio,
], ids=["base", "anthropic", "commandcode", "router", "custom-endpoint", "pricing", "manifest", "reasoning", "ollama", "lmstudio"])
def test_an_endless_model_list_is_abandoned_at_the_limit(server, fetch):
    assert not fetch(f"http://127.0.0.1:{server.server_port}/endless/v1")
    assert server.paths, "the endpoint was never asked"
    assert server.sent < SERVER_CAP


def test_a_normal_model_list_still_loads(server):
    base = f"http://127.0.0.1:{server.server_port}/ok/v1"
    assert ProviderProfile(name="t", base_url=base).fetch_models() == ["model-a", "model-b"]
    assert _custom_endpoint(base) == ["model-a", "model-b"]


def test_the_body_of_a_redirect_is_not_read(server):
    base = f"http://127.0.0.1:{server.server_port}/moved/v1"
    assert ProviderProfile(name="t", base_url=base).fetch_models() == ["model-a", "model-b"]
    _manifest(base)  # a document without the manifest's fields: only what it read counts
    assert server.paths.count("/ok/v1/models") == 2
    assert server.sent < SERVER_CAP


def test_public_pricing_does_not_read_the_body_of_a_redirect(server, monkeypatch):
    from hermes_cli.models_pricing import fetch_ai_gateway_pricing

    monkeypatch.setattr("hermes_constants.AI_GATEWAY_BASE_URL", f"http://127.0.0.1:{server.server_port}/moved/v1")
    fetch_ai_gateway_pricing(force_refresh=True)
    assert server.paths[-1] == "/ok/v1/models"
    assert server.sent < SERVER_CAP


def test_gzip_limit_holds_for_the_unpacked_size(monkeypatch):
    from hermes_cli import models

    class _Reply:
        headers = {"Content-Encoding": "gzip"}

        def __init__(self, document):
            self.body = gzip.compress(json.dumps(document).encode())

        def read(self, size=-1):
            return self.body if size < 0 else self.body[:size]

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def get(document):
        return models._get_json("https://models.example/list", timeout=1.0, headers={"Accept-Encoding": "gzip"},
                                opener=lambda _req, **_kwargs: _Reply(document))

    monkeypatch.setattr(response_body.read_json_limited, "__defaults__", (LIMIT,))
    assert get({"data": MODELS}) == {"data": MODELS}
    with pytest.raises(ValueError, match="larger than"):
        get({"pad": "x" * (LIMIT + 1)})
