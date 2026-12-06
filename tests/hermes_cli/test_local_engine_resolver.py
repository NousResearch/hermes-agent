"""A model qualified with a registered local engine resolves through that engine, not server.json."""

import pytest

from agent.local_engine import EngineBusy, EngineUnavailable
from hermes_cli.runtime_provider import resolve_runtime_provider
from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError
from tests._fixtures.local_engine import FakeEngine


@pytest.fixture
def engine(hermes_home, register_local_engine):
    hermes_home.write_config({"model": {"provider": "llamacpp", "default": "strata:q"}})
    return register_local_engine(FakeEngine())


def test_engine_model_resolves_through_engine(engine):
    rt = resolve_runtime_provider(requested="llamacpp", target_model="strata:q")
    assert rt["provider"] == "custom" and rt["source"] == "local-runtime"
    assert rt["base_url"] == "http://127.0.0.1:9" and rt["api_key"] == "k" and rt["local_engine"] == "strata"
    assert rt["requested_provider"] == "llamacpp"
    assert engine.calls == [("q", 20.0)]


def test_default_model_used_when_no_target(engine):
    assert resolve_runtime_provider(requested="llamacpp")["local_engine"] == "strata"
    assert engine.calls == [("q", 20.0)]


def test_empty_engine_key_falls_back_and_explicit_key_wins(engine):
    engine._api_key = ""
    assert resolve_runtime_provider(requested="llamacpp", target_model="strata:q")["api_key"] == "no-key-required"
    rt = resolve_runtime_provider(requested="llamacpp", target_model="strata:q", explicit_api_key="mine")
    assert rt["api_key"] == "mine"


def test_engine_unavailable_maps_to_local_runtime_error(engine):
    engine.error = EngineUnavailable("Strata is stopped — Start it in Local Models")
    with pytest.raises(LocalRuntimeUnavailableError, match="Strata is stopped") as ei:
        resolve_runtime_provider(requested="llamacpp", target_model="strata:q")
    assert ei.value.error_code == "local_runtime_unavailable" and ei.value.retryable is False


def test_engine_busy_is_retryable(engine):
    engine.error = EngineBusy("Strata is loading q")
    with pytest.raises(LocalRuntimeUnavailableError, match="loading q") as ei:
        resolve_runtime_provider(requested="llamacpp", target_model="strata:q")
    assert ei.value.retryable is True


def test_unregistered_engine_prefix_is_a_typed_error(hermes_home):
    """The engine plugin is disabled: ``strata:q`` must not fall into the llama.cpp path."""
    hermes_home.write_config({"model": {"provider": "llamacpp", "default": "strata:q"}})
    with pytest.raises(LocalRuntimeUnavailableError, match="'strata' isn't installed or enabled") as ei:
        resolve_runtime_provider(requested="llamacpp", target_model="strata:q")
    assert ei.value.retryable is False


def test_staged_llamacpp_id_with_a_colon_keeps_llamacpp_path(hermes_home, monkeypatch):
    monkeypatch.setattr("hermes_cli.local_runtime.bootstrap.staged_model_ids", lambda: ["gemma:2b"])
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
                        lambda config=None: {"base_url": "http://127.0.0.1:18434/v1", "api_key": "sk"})
    rt = resolve_runtime_provider(requested="llamacpp", target_model="gemma:2b")
    assert "local_engine" not in rt and rt["base_url"] == "http://127.0.0.1:18434/v1"


def test_bare_model_keeps_llamacpp_path(engine, monkeypatch):
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
                        lambda config=None: {"base_url": "http://127.0.0.1:18434/v1", "api_key": "sk"})
    rt = resolve_runtime_provider(requested="llamacpp", target_model="Qwen3.8")
    assert "local_engine" not in rt and rt["base_url"] == "http://127.0.0.1:18434/v1" and rt["api_key"] == "sk"
    assert engine.calls == []

