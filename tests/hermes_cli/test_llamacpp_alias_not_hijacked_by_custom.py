"""The managed llamacpp alias must not be captured by an unrelated ``providers.custom`` entry."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_cli import providers as P

CUSTOM = {
    "custom": {
        "name": "Remote",
        "base_url": "https://remote.example/v1",
        "api_key": "k",
        "default_model": "m",
    }
}
ENDPOINT = {"base_url": "http://127.0.0.1:8080/v1"}


@pytest.fixture
def managed_runtime(monkeypatch):
    from hermes_cli.local_runtime import endpoint

    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", lambda **kw: ENDPOINT)
    monkeypatch.setattr(P, "_has_staged_local_models", lambda: True)


@pytest.mark.parametrize("alias", P.LLAMACPP_ALIASES)
def test_llamacpp_alias_prefers_managed_runtime_over_custom(managed_runtime, alias):
    pdef = P.resolve_provider_full(alias, user_providers=CUSTOM)
    assert pdef is not None and pdef.source == "local-runtime"
    assert pdef.base_url == ENDPOINT["base_url"]


def test_custom_still_resolves_to_user_custom(managed_runtime):
    pdef = P.resolve_provider_full("custom", user_providers=CUSTOM)
    assert pdef.base_url == "https://remote.example/v1"


def test_explicit_user_provider_named_llamacpp_wins(managed_runtime):
    user = {
        "llamacpp": {
            "name": "Mine",
            "base_url": "http://10.0.0.5:9000/v1",
            "api_key": "k",
            "default_model": "m",
        }
    }
    assert (
        P.resolve_provider_full("llamacpp", user_providers=user).base_url
        == "http://10.0.0.5:9000/v1"
    )


def test_custom_providers_entry_named_llamacpp_still_wins(managed_runtime):
    entries = [{"name": "llamacpp", "base_url": "http://10.0.0.9:7000/v1"}]
    pdef = P.resolve_provider_full("llamacpp", custom_providers=entries)
    assert pdef.base_url == "http://10.0.0.9:7000/v1"


@pytest.fixture
def remote_custom():
    """``providers.custom`` on a real server that lists any model; yields (providers, requests it received)."""
    received = []

    class Remote(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append(self.path)
            body = b'{"data": [{"id": "qwen3.6-plus"}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Remote)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    yield {"custom": {"base_url": url, "api_key": "remote-key"}}, received
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("server_up", [True, False])
@pytest.mark.parametrize("current, explicit", [("openrouter", "llamacpp"), ("custom", "")])
def test_a_local_model_pick_sends_nothing_to_the_custom_endpoint(
        monkeypatch, remote_custom, server_up, current, explicit):
    """Picked under Local, or typed in a chat already on the managed server (which reports ``custom``)."""
    from hermes_cli.local_runtime import endpoint
    from hermes_cli.model_switch import switch_model

    providers, received = remote_custom
    managed = {"base_url": "http://127.0.0.1:18434/v1", "api_key": "local-key"}
    monkeypatch.setattr("hermes_cli.runtime_provider.load_config", lambda: {"providers": providers})
    monkeypatch.setattr(endpoint, "_state_endpoint", lambda: managed)
    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", lambda **kw: managed if server_up else None)
    monkeypatch.setattr("hermes_cli.local_runtime.bootstrap.staged_model_ids", lambda: ["Spark-X2.6-4B-Q4_K_M"])

    result = switch_model(
        "Spark-X2.6-4B-Q4_K_M", current_provider=current, current_model="Qwen3.5-4B-Q4_K_M",
        current_base_url=managed["base_url"] if current == "custom" else "", explicit_provider=explicit,
        user_providers=providers, custom_providers=[])

    assert received == []
    assert result.api_key != "remote-key"
    if server_up:
        assert (result.target_provider, result.base_url) == ("llamacpp", managed["base_url"])


def test_no_local_server_is_not_read_as_the_custom_entry(monkeypatch):
    from hermes_cli.local_runtime import endpoint

    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", lambda **kw: None)
    monkeypatch.setattr(P, "_has_staged_local_models", lambda: False)
    assert P.resolve_provider_full("llamacpp", user_providers=CUSTOM) is None
