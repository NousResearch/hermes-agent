"""An explicitly requested local alias must not inherit another provider's model.base_url.

ECCO-0 H4 reproduction: --provider ollama inherited a stale llamacpp URL and
continued retrying the wrong local endpoint instead of refusing unknown routing.
"""

from types import SimpleNamespace

import pytest
import requests

from hermes_cli import runtime_provider as rp


@pytest.fixture(autouse=True)
def isolate_local_routes(monkeypatch):
    def reject_http(*args, **kwargs):
        pytest.fail("Resolving a configured model should not contact a local server")

    monkeypatch.setattr(requests, "get", reject_http)
    monkeypatch.setattr(
        rp,
        "load_pool",
        lambda _provider: SimpleNamespace(has_credentials=lambda: False),
    )
    for name in (
        "CUSTOM_BASE_URL", "CUSTOM_API_KEY", "OPENAI_API_KEY", "OLLAMA_API_KEY",
        "OPENROUTER_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("requested", "configured"),
    [("ollama", "llamacpp"), ("vllm", "ollama"), ("ollama", "custom")],
)
def test_local_alias_refuses_another_providers_saved_endpoint(
    monkeypatch, requested, configured
):
    url = "http://127.0.0.1:59041/v1"
    monkeypatch.setattr(
        rp,
        "load_config",
        lambda: {"model": {"provider": configured, "base_url": url, "default": "test-model"}},
    )

    with pytest.raises(
        rp.AuthError, match=rf"provider '{requested}' has no endpoint"
    ) as error:
        rp.resolve_runtime_provider(requested=requested)
    assert (error.value.provider, error.value.code) == (requested, "missing_base_url")
    assert f"providers.{requested}.base_url" in str(error.value)
    assert f"model.provider to '{requested}' and model.base_url" in str(error.value)


@pytest.mark.parametrize("requested", ["ollama", "local"])
def test_matching_or_generic_local_alias_keeps_saved_endpoint(monkeypatch, requested):
    url = "http://127.0.0.1:11434/v1"
    monkeypatch.setattr(
        rp,
        "load_config",
        lambda: {"model": {"provider": "ollama", "base_url": url, "default": "test-model"}},
    )
    runtime = rp.resolve_runtime_provider(requested=requested)
    assert (runtime["provider"], runtime["base_url"], runtime["api_key"]) == (
        "custom",
        url,
        "no-key-required",
    )


def test_explicit_local_endpoint_overrides_different_saved_provider(monkeypatch):
    stale_url = "http://127.0.0.1:59041/v1"
    correct_url = "http://127.0.0.1:11434/v1"
    monkeypatch.setattr(
        rp,
        "load_config",
        lambda: {"model": {"provider": "llamacpp", "base_url": stale_url, "default": "test-model"}},
    )
    runtime = rp.resolve_runtime_provider(
        requested="ollama", explicit_base_url=correct_url
    )
    assert runtime["base_url"] == correct_url
    assert runtime["provider"] == "custom"


@pytest.mark.parametrize("key_field", ["api_key", "key_env"])
@pytest.mark.parametrize("path", ["/v1", "/other/v1"], ids=["same-url", "different-url"])
def test_env_selected_local_endpoint_keeps_key_bound_to_saved_url(monkeypatch, key_field, path):
    origin = "http://127.0.0.1:8000"
    key = "test-key-for-vllm-proxy"
    monkeypatch.setenv("TEST_VLLM_KEY", key)
    model = {
        "provider": "vllm",
        "base_url": origin + "/v1",
        "default": "test-model",
        key_field: key if key_field == "api_key" else "TEST_VLLM_KEY",
    }
    monkeypatch.setattr(rp, "load_config", lambda: {"model": model})
    monkeypatch.setenv("CUSTOM_BASE_URL", origin + path + "/")

    runtime = rp.resolve_runtime_provider(requested="ollama")

    assert runtime["base_url"] == origin + path
    assert runtime["api_key"] == (key if path == "/v1" else "no-key-required")
