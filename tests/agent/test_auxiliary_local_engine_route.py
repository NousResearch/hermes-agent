"""Auxiliary slots on a plugin engine's model resolve through that engine, never the llama.cpp server.

The Strata migration rewrites ``auxiliary.*`` slots to ``{provider: llamacpp, model: strata:<id>}``;
the auxiliary client resolves ``llamacpp`` without the agent's runtime (no ``main_runtime``), so it
must dispatch on the model id the way the main resolver does.
"""

from __future__ import annotations

import pytest

from agent import auxiliary_client as aux
from agent.local_engine import EngineUnavailable
from tests._fixtures.local_engine import FakeEngine

_LLAMA = {"base_url": "http://127.0.0.1:18434/v1", "api_key": "llama-key"}
_ENGINE_URL = "http://127.0.0.1:9"


@pytest.fixture
def llama_running(monkeypatch):
    """The managed llama.cpp server is up (a wrong route would land here)."""
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
                        lambda config=None, **kw: dict(_LLAMA))


@pytest.fixture
def strata(hermes_home, register_local_engine):
    hermes_home.write_config({"model": {"provider": "llamacpp", "default": "strata:q"}})
    aux._client_cache.clear()
    yield register_local_engine(FakeEngine())
    aux._client_cache.clear()


def _url(client):
    """The client's host root: the OpenAI-compatible client adds ``/v1`` to a bare engine URL."""
    return str(client.base_url).rstrip("/").removesuffix("/v1")


def test_explicit_slot_resolves_through_the_engine(strata, llama_running):
    client, model = aux.resolve_provider_client("llamacpp", "strata:q")
    assert _url(client) == _ENGINE_URL and client.api_key == "k" and model == "strata:q"
    assert strata.calls == [("q", 20.0)]


def test_slot_without_a_model_follows_the_configured_engine_default(strata, llama_running):
    client, _ = aux.resolve_provider_client("llamacpp")
    assert _url(client) == _ENGINE_URL


def test_cached_client_resolves_through_the_engine(strata, llama_running):
    client, model = aux._get_cached_client("llamacpp", "strata:q", task="compression")
    assert _url(client) == _ENGINE_URL and model == "strata:q"


def test_auto_route_without_the_agent_runtime(strata, llama_running):
    client, model, _label = aux._resolve_auto_route(None, task="compression")
    assert _url(client) == _ENGINE_URL and model == "strata:q"


def test_main_agent_model_fallback(strata, llama_running):
    client, model, label = aux._try_main_agent_model_fallback("openrouter", task="compression")
    assert _url(client) == _ENGINE_URL and model == "strata:q" and label == "main-agent(llamacpp)"


def test_vision_backends_list_the_engine_when_llamacpp_is_off(strata, monkeypatch):
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint", lambda config=None, **kw: None)
    assert "llamacpp" in aux.get_available_vision_backends()


def test_stopped_engine_resolves_to_nothing_with_its_message(strata, llama_running, caplog):
    strata.error = EngineUnavailable("Strata is stopped — Start it in Local Models")
    assert aux.resolve_provider_client("llamacpp", "strata:q") == (None, None)
    assert "Strata is stopped" in caplog.text


def test_bare_llamacpp_model_keeps_the_llamacpp_server(strata, llama_running):
    client, _ = aux.resolve_provider_client("llamacpp", "Qwen3-8B-Q4_K_M")
    assert _url(client) == "http://127.0.0.1:18434" and client.api_key == "llama-key"
    assert strata.calls == []


def test_engine_enabled_only_in_another_profile_never_reaches_llamacpp(hermes_home, register_local_engine,
                                                                       llama_running, tmp_path):
    from agent import local_engine_registry as reg

    hermes_home.write_config({"model": {"provider": "llamacpp", "default": "strata:q"}})
    reg.register_provider(FakeEngine(), scope=str(tmp_path / "other-profile"))
    aux._client_cache.clear()
    assert aux.resolve_provider_client("llamacpp", "strata:q") == (None, None)
