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


def _switch(providers, current, **kw):
    from hermes_cli.model_switch import switch_model
    return switch_model("Spark-X2.6-4B-Q4_K_M", current_provider=current, current_model="Qwen3.5-4B-Q4_K_M",
                        user_providers=providers, custom_providers=[], **kw)


@pytest.fixture
def local_library(monkeypatch, remote_custom):
    providers, received = remote_custom
    monkeypatch.setattr("hermes_cli.runtime_provider.load_config", lambda: {"providers": providers})
    monkeypatch.setattr("hermes_cli.local_runtime.bootstrap.staged_model_ids", lambda: ["Spark-X2.6-4B-Q4_K_M"])
    return providers, received


@pytest.mark.parametrize("current, explicit", [("openrouter", "llamacpp"), ("custom", "")])
def test_a_local_model_pick_sends_nothing_to_the_custom_endpoint(monkeypatch, local_library, current, explicit):
    """Picked under Local, or typed in a chat already on the managed server (which reports ``custom``)."""
    from hermes_cli.local_runtime import endpoint

    providers, received = local_library
    managed = {"base_url": "http://127.0.0.1:18434/v1", "api_key": "local-key"}
    monkeypatch.setattr(endpoint, "_state_endpoint", lambda: managed)
    result = _switch(providers, current, explicit_provider=explicit,
                     current_base_url=managed["base_url"] if current == "custom" else "")
    assert received == []
    assert (result.target_provider, result.base_url, result.api_key) == ("llamacpp", managed["base_url"], "local-key")


@pytest.mark.parametrize("current, explicit", [("openrouter", "llamacpp"), ("custom", "")])
def test_a_local_model_pick_without_a_server_is_refused(monkeypatch, local_library, current, explicit):
    """No server state at all: the chat's own record (``requested_provider``) is what still says Local."""
    from hermes_cli.local_runtime import detect
    from hermes_cli.local_runtime.recovery import read_state

    providers, received = local_library
    monkeypatch.setattr(detect, "detect_server", lambda **kw: None)
    assert not read_state()
    url = "http://127.0.0.1:18434/v1" if current == "custom" else ""
    result = _switch(providers, P.managed_local_identity(current, url, "llamacpp"), explicit_provider=explicit,
                     current_base_url=url)
    assert received == []
    assert not result.success and "local model server" in result.error_message
    assert result.local_pick_failed == ("server" if current != "custom" else "")  # a chat already on Local has no other route to protect


@pytest.mark.parametrize("requested, url, expected", [
    ("llamacpp", "http://127.0.0.1:51489/v1", "llamacpp"),
    ("custom", "http://127.0.0.1:51489/v1", "custom"),
    ("ollama", "http://127.0.0.1:11434/v1", "custom"),
    ("lmstudio", "http://127.0.0.1:1234/v1", "custom"),
    ("llamacpp", "http://10.0.0.5:9000/v1", "custom"),  # an explicit --base-url on another machine
])
def test_only_the_local_alias_on_this_machine_is_the_managed_server(requested, url, expected):
    from hermes_cli.runtime_provider_custom import session_provider_identity
    assert P.managed_local_identity("custom", url, requested) == expected
    assert session_provider_identity("custom", requested, url, config={}) == expected


def test_no_local_server_is_not_read_as_the_custom_entry(monkeypatch):
    from hermes_cli.local_runtime import endpoint

    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", lambda **kw: None)
    monkeypatch.setattr(P, "_has_staged_local_models", lambda: False)
    assert P.resolve_provider_full("llamacpp", user_providers=CUSTOM) is None


@pytest.mark.parametrize("section", ["providers", "custom_providers"])
@pytest.mark.parametrize("name", ["llamacpp", "llama.cpp", "llama-cpp", "local", "ollama", "vllm"])
def test_a_second_model_typed_on_the_users_own_server_of_that_name_stays_there(tmp_path, monkeypatch, section, name):
    """Not on the managed server, and not at ``providers.custom``, also for a model the entry does not list."""
    import json
    import threading

    from hermes_cli.config import get_compatible_custom_providers, load_config
    from hermes_cli.model_switch import switch_model
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from tests.fixtures.local_and_custom_servers import StandIns, _server
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    servers = StandIns(tmp_path)
    own = _server("own", ["mine-1"], lambda raw: None)
    threading.Thread(target=own.serve_forever, daemon=True).start()
    try:
        servers.config("custom:custom")
        path, url = tmp_path / "config.yaml", f"http://127.0.0.1:{own.server_port}/v1"
        config = json.loads(path.read_text())
        if section == "providers":
            config["providers"][name] = {"base_url": url, "api_key": "own-server-key", "default_model": "mine-1"}
        else:
            config["custom_providers"] = [{"name": name, "base_url": url, "api_key": "own-server-key", "model": "mine-1"}]
        path.write_text(json.dumps(config))
        config = load_config()
        chat = resolve_runtime_provider(requested=name)
        assert chat["base_url"] == url
        result = switch_model("mine-2", P.managed_local_identity(chat["provider"], url, chat["requested_provider"]),
                              "mine-1", url, chat["api_key"], user_providers=config.get("providers"),
                              custom_providers=get_compatible_custom_providers(config))
        assert result.success, result.error_message
        assert (result.base_url, result.api_key) == (url, "own-server-key")
    finally:
        own.shutdown()
        own.server_close()
        servers.close()


@pytest.mark.parametrize("custom_entry", [True, False])
@pytest.mark.parametrize("name", ["llamacpp", "llama.cpp", "llama-cpp"])
def test_a_typed_address_is_the_users_own_server_whatever_the_alias(tmp_path, monkeypatch, name, custom_entry):
    """``--provider llamacpp --base-url <url>`` then ``/model m2`` on CLI and TUI: same address, same key."""
    import json

    from hermes_cli.config import load_config
    from hermes_cli.local_runtime import detect
    from hermes_cli.model_switch import switch_model
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from hermes_cli.runtime_provider_custom import session_provider_identity
    from tests.fixtures.local_and_custom_servers import OwnServer, StandIns
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(detect, "detect_server", lambda **kw: None)
    servers, own = StandIns(tmp_path), OwnServer()
    try:
        servers.config("custom:custom")
        if not custom_entry:
            (tmp_path / "config.yaml").write_text(json.dumps({"model": {"default": "m1"}}))
        chat = resolve_runtime_provider(requested=name, explicit_base_url=own.url, explicit_api_key="typed-key")
        assert session_provider_identity(chat["provider"], chat["requested_provider"], own.url) == "custom"
        result = switch_model("m2", P.managed_local_identity(chat["provider"], own.url, chat["requested_provider"]),
                              "m1", own.url, "typed-key", user_providers=load_config().get("providers"))
        assert result.success, result.error_message
        assert (result.base_url, result.api_key) == (own.url, "typed-key")
    finally:
        own.close()
        servers.close()
