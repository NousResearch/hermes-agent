"""Plugin-engine models declare their own context window; no endpoint probe is needed."""

from unittest.mock import patch

from agent import model_metadata
from agent.local_engine import EngineModel
from tests._fixtures.local_engine import FakeEngine

_URL = "http://127.0.0.1:9"


def _no_http(*_a, **_k):
    raise AssertionError("network probe must not run")


def test_engine_declared_context_length_wins_without_probe(register_local_engine):
    engine = register_local_engine(FakeEngine())
    engine.list_models = lambda: [EngineModel(id="q", display_name="Q", context_length=65536)]
    with patch("requests.get", _no_http), patch("httpx.get", _no_http), \
            patch.object(model_metadata, "_resolve_custom_endpoint_context_length", _no_http):
        assert model_metadata.get_model_context_length("strata:q", base_url=_URL, provider="custom") == 65536


def test_engine_without_context_length_falls_through(register_local_engine):
    register_local_engine(FakeEngine())  # model "q" has context_length=None
    with patch.object(model_metadata, "_resolve_custom_endpoint_context_length", return_value=4321) as probe:
        assert model_metadata.get_model_context_length("strata:q", base_url=_URL, provider="custom") == 4321
    probe.assert_called_once()


def test_raising_list_models_falls_through(register_local_engine):
    engine = register_local_engine(FakeEngine())

    def boom():
        raise RuntimeError("engine down")

    engine.list_models = boom
    with patch.object(model_metadata, "_resolve_custom_endpoint_context_length", return_value=4321):
        assert model_metadata.get_model_context_length("strata:q", base_url=_URL, provider="custom") == 4321


def test_unregistered_prefix_is_not_an_engine_id(register_local_engine):
    register_local_engine(FakeEngine())
    with patch.object(model_metadata, "_resolve_custom_endpoint_context_length", return_value=777) as probe:
        assert model_metadata.get_model_context_length("ollama:tag", base_url=_URL, provider="custom") == 777
    probe.assert_called_once()
