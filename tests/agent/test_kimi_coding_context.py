from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.agent_init import _init_anthropic_client
from agent.model_metadata import get_model_context_length
from hermes_cli.models_catalog_static import _PROVIDER_MODELS


CANONICAL_KIMI_CODING_URL = "https://api.kimi.com/coding"
CANONICAL_KIMI_CODING_URLS = (CANONICAL_KIMI_CODING_URL, CANONICAL_KIMI_CODING_URL + "/v1")


def _without_external_metadata():
    return (
        patch("agent.model_metadata.get_cached_context_length", return_value=None),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
        patch("agent.model_metadata.fetch_endpoint_model_metadata", return_value={}),
        patch("agent.model_metadata._query_ollama_api_show", return_value=None),
        patch("agent.models_dev.lookup_models_dev_context", return_value=None),
    )


@pytest.mark.parametrize("model", ["k3.1-pro", "k3.1-pro-highspeed", "k3.2-flash"])
def test_kimi_coding_context_is_one_mi_only_on_canonical_endpoint(model):
    """A missing endpoint-scoped entry would silently compress these models at 256K."""
    patches = _without_external_metadata()
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        for base_url in CANONICAL_KIMI_CODING_URLS:
            assert get_model_context_length(
                model, provider="kimi-coding", base_url=base_url
            ) == 1_048_576
        for base_url in (
            "https://api.moonshot.ai/v1",
            "https://api.moonshot.cn/v1",
            "https://example.invalid/coding",
            "https://api.kimi.com.evil.test/coding",
            "http://api.kimi.com/coding",
        ):
            assert get_model_context_length(
                model, provider="kimi-coding", base_url=base_url
            ) == 256_000


def test_kimi_k32_flash_is_in_builtin_picker_catalog():
    assert "k3.2-flash" in _PROVIDER_MODELS["kimi-coding"]


def test_anthropic_initializer_publishes_kimi_endpoint_for_context_resolution():
    """Dropping agent.base_url makes the context engine miss endpoint-scoped Kimi metadata."""
    agent = SimpleNamespace(
        provider="kimi-coding", model="k3.1-pro", quiet_mode=True, base_url=""
    )
    _init_anthropic_client(agent, "test-key", CANONICAL_KIMI_CODING_URL, None)

    assert agent.base_url == CANONICAL_KIMI_CODING_URL
    patches = _without_external_metadata()
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        assert get_model_context_length(
            agent.model, provider=agent.provider, base_url=agent.base_url
        ) == 1_048_576


def test_anthropic_initializer_keeps_empty_base_url_as_string():
    agent = SimpleNamespace(
        provider="kimi-coding", model="k3.1-pro", quiet_mode=True, base_url=""
    )
    _init_anthropic_client(agent, "test-key", None, None)

    assert agent.base_url == ""
