"""The managed llamacpp alias must not be captured by an unrelated ``providers.custom`` entry."""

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


def test_without_managed_runtime_legacy_alias_to_custom_is_preserved(monkeypatch):
    from hermes_cli.local_runtime import endpoint

    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", lambda **kw: None)
    monkeypatch.setattr(P, "_has_staged_local_models", lambda: False)
    assert (
        P.resolve_provider_full("llamacpp", user_providers=CUSTOM).base_url
        == "https://remote.example/v1"
    )


def test_custom_providers_entry_named_llamacpp_still_wins(managed_runtime):
    entries = [{"name": "llamacpp", "base_url": "http://10.0.0.9:7000/v1"}]
    pdef = P.resolve_provider_full("llamacpp", custom_providers=entries)
    assert pdef.base_url == "http://10.0.0.9:7000/v1"
