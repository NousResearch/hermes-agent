"""First-class SubQ provider: resolution, auth key, and Savant request constraints."""

import importlib.util
from pathlib import Path

from hermes_cli.providers import get_provider, normalize_provider
from providers.base import OMIT_TEMPERATURE


def _load_subq_profile():
    # plugins/model-providers is not a Python package path (hyphenated dir).
    path = (Path(__file__).resolve().parents[2] / "plugins" / "model-providers" / "subq" / "__init__.py")
    spec = importlib.util.spec_from_file_location("subq_provider_profile", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.subq


subq = _load_subq_profile()


def test_subq_alias_and_provider_resolution():
    assert normalize_provider("subquadratic") == "subq"
    provider = get_provider("subq", allow_network=False)
    assert provider is not None
    assert provider.id == "subq"
    assert provider.name == "SubQ"
    assert provider.base_url == "https://api.subq.ai/v1"
    assert "SUBQ_API_KEY" in provider.api_key_env_vars


def test_subq_savant_request_constraints():
    capabilities = subq.model_capabilities["subq-savant-1.4"]
    assert capabilities["context_window"] == 4_000_000
    assert capabilities["supports_reasoning"] is True
    assert "temperature" in capabilities["unsupported_params"]
    assert subq.fixed_temperature is OMIT_TEMPERATURE
    assert subq.default_reasoning_config("subq-savant-1.4") == {"reasoning_effort": "high"}
    assert subq.supported_reasoning_efforts("subq-savant-1.4") == ("low", "high", "max")


def test_subq_snap_is_not_a_chat_model():
    assert "subq-snap-1.2" not in subq.model_capabilities
    assert subq.fallback_models == ("subq-savant-1.4",)
