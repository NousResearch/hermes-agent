"""Metadata probes authenticate the way the configured route authenticates that exact URL (#75479, #158099, #148852)."""

import http.server
import threading

import pytest

from agent.model_metadata import get_model_context_length
from hermes_cli.config import save_config

KEY = "sk-probe-test-0001"


@pytest.fixture()
def gated_server():
    """An OpenAI-compatible endpoint that lists its models only to a request carrying the expected auth."""
    seen: list[tuple[int, str, str, str]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            auth, gateway = self.headers.get("Authorization", ""), self.headers.get("api-key", "")
            seen.append((self.server.server_port, self.path, auth, gateway))
            if self.path != "/v1/models" or not (auth == f"Bearer {KEY}" or gateway == "gw-secret"):
                self.send_response(401 if self.path == "/v1/models" else 404)
                self.end_headers()
                return
            body = b'{"data": [{"id": "probe-model", "context_length": 123456}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    servers = [http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) for _ in range(2)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    yield [f"http://127.0.0.1:{s.server_port}/v1" for s in servers], seen
    for server in servers:
        server.shutdown()


def test_keyless_caller_probes_the_configured_endpoint_with_its_key(gated_server):
    """A caller that drops the key (a restored session, pricing) still reads the window, and an
    endpoint the config does not own never receives that key."""
    (configured, other), seen = gated_server
    save_config({"model": {"provider": "custom", "base_url": configured, "api_key": KEY, "default": "probe-model"}})

    assert get_model_context_length("probe-model", base_url=configured, api_key="", provider="custom") == 123456
    assert get_model_context_length("probe-model", base_url=other, api_key="", provider="custom") != 123456
    other_port = int(other.rsplit(":", 1)[1].split("/")[0])
    assert {auth for port, _path, auth, _gw in seen if port == other_port} == {""}


def test_main_endpoint_default_headers_ride_its_metadata_probe(gated_server):
    """A gateway that authenticates with a configured header (``model.default_headers``) answers the probe."""
    (configured, _other), seen = gated_server
    save_config({"model": {"provider": "custom", "base_url": configured, "api_key": "backend-key",
                           "default": "probe-model", "default_headers": {"api-key": "gw-secret"}}})

    assert get_model_context_length("probe-model", base_url=configured, api_key="backend-key", provider="custom") == 123456
    assert any(entry[1:] == ("/v1/models", "Bearer backend-key", "gw-secret") for entry in seen)
