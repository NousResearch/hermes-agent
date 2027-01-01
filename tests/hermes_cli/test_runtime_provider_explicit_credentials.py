"""An explicit launch credential belongs to the selected endpoint regardless of its JWT claims."""

import base64
import json

import pytest

from hermes_cli import runtime_provider as rp


@pytest.fixture
def explicit_key():
    # An unrelated issuer is free to use the same OAuth scope as Nous.
    claims = {"iss": "https://issuer.example", "scope": "inference:invoke", "exp": 4102444800}
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"eyJhbGciOiJub25lIn0.{payload}.made-up-signature"


@pytest.mark.parametrize("route", ["named", "pooled", "bare", "direct-alias", "nous-host", "openrouter-host"])
def test_custom_provider_explicit_key_precedence(monkeypatch, explicit_key, route):
    url = {"nous-host": "https://inference-api.nousresearch.com/v1",
           "openrouter-host": "https://openrouter.ai/api/v1"}.get(route, "https://third-party.example/v1")
    entry = {"name": "third-party", "base_url": url, "api_key": "made-up-config-key"}
    requested = "custom:third-party"
    config = {"custom_providers": [entry]}
    if route in {"bare", "direct-alias", "openrouter-host"}:
        requested = "custom"
        config = {"model": {"provider": "custom", "base_url": url, "api_key": entry["api_key"]}}
    monkeypatch.setattr(rp, "load_config", lambda: config)
    if route == "openrouter-host":
        monkeypatch.setenv("OPENROUTER_API_KEY", "made-up-router-key")
    if route in {"pooled", "openrouter-host"}:
        monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *args, **kwargs: {
            "provider": "custom", "api_mode": "chat_completions", "base_url": url, "api_key": "made-up-pool-key"})
    runtime = rp.resolve_runtime_provider(requested=requested, explicit_api_key=explicit_key,
                                          explicit_base_url=url if route == "direct-alias" else None)
    assert (runtime["provider"], runtime["base_url"], runtime["api_key"]) == ("custom", url, explicit_key)


def test_custom_provider_without_key_uses_placeholder(monkeypatch):
    entry = {"name": "third-party", "base_url": "https://third-party.example/v1"}
    monkeypatch.setattr(rp, "load_config", lambda: {"custom_providers": [entry]})
    runtime = rp.resolve_runtime_provider(requested="custom:third-party")
    assert runtime["api_key"] == "no-key-required"


def test_nous_provider_uses_portal_credential(monkeypatch, explicit_key):
    monkeypatch.setattr(rp, "load_config", dict)
    monkeypatch.setattr(rp, "resolve_nous_runtime_credentials", lambda **kwargs: {
        "base_url": "https://inference-api.nousresearch.com/v1", "api_key": explicit_key,
        "source": "portal", "expires_at": None})
    runtime = rp.resolve_runtime_provider(requested="nous")
    assert (runtime["provider"], runtime["api_key"]) == ("nous", explicit_key)


def test_openrouter_mirror_prefers_explicit_key(monkeypatch, explicit_key):
    url = "https://mirror.example/v1"
    monkeypatch.setattr(rp, "load_config", dict)
    monkeypatch.setenv("OPENROUTER_BASE_URL", url)
    monkeypatch.setenv("OPENROUTER_API_KEY", "made-up-router-key")
    runtime = rp.resolve_runtime_provider(requested="openrouter", explicit_api_key=explicit_key)
    assert (runtime["base_url"], runtime["api_key"]) == (url, explicit_key)


def test_managed_llamacpp_prefers_explicit_key(monkeypatch, explicit_key):
    url = "http://localhost:8080/v1"
    monkeypatch.setattr(rp, "load_config", dict)
    monkeypatch.setattr("hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
                        lambda **kwargs: {"base_url": url, "api_key": "made-up-local-key"})
    runtime = rp.resolve_runtime_provider(requested="llamacpp", explicit_api_key=explicit_key)
    assert (runtime["base_url"], runtime["api_key"]) == (url, explicit_key)
