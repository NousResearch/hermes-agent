"""An unrelated API key is not a fallback for a named subscription."""

import pytest

import providers
from agent.subagents.config import _resolve_delegation_credentials
from hermes_cli.auth import PROVIDER_REGISTRY, AuthError
from hermes_cli.runtime_provider import resolve_runtime_provider, resolve_runtime_with_fallback
from providers.base import ProviderProfile


@pytest.fixture
def subscription(monkeypatch, request):
    name = "delegated-signin"
    monkeypatch.setenv("OPENROUTER_API_KEY", "unrelated-key")
    providers.register_provider(ProviderProfile(name=name, auth_type="oauth_external", base_url="https://example.invalid/v1"))
    request.addfinalizer(lambda: (providers._REGISTRY.pop(name, None), PROVIDER_REGISTRY.pop(name, None)))
    return {"provider": name, "model": "primary"}


def test_no_implicit_paid_route(subscription):
    with pytest.raises(ValueError, match="delegated-signin") as error:
        _resolve_delegation_credentials({**subscription, "fallback_providers": []}, None)
    assert isinstance(error.value.__cause__, AuthError)
    assert error.value.__cause__.provider == subscription["provider"]
    assert resolve_runtime_provider(requested="openrouter")["api_key"] == "unrelated-key"


def test_declared_backup_owns_child_model_and_endpoint(subscription):
    backup = {"provider": "custom", "model": "backup", "base_url": "http://127.0.0.1:9555/v1", "api_key": "local"}
    unavailable = {"provider": "deepseek", "model": "unkeyed", "base_url": "https://api.deepseek.com/v1"}
    config = {**subscription, "fallback_providers": [unavailable, backup]}
    runtime, entry = resolve_runtime_with_fallback(config, requested=subscription["provider"])
    assert entry and entry["model"] == backup["model"]
    child = _resolve_delegation_credentials(config, None)
    assert _resolve_delegation_credentials({**config, "base_url": "https://example.invalid/v1",
                                             "api_mode": "anthropic_messages"}, None) == child
    assert _resolve_delegation_credentials({**unavailable, "fallback_providers": [backup]}, None) == child
    assert child["model"] == backup["model"]
    for key in ("provider", "base_url", "api_key"):
        assert child[key] == runtime[key] == backup[key]
