"""Mistral AI as a chat provider: routing, credentials, curated models and ``hermes status`` rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import providers
from hermes_cli import models, status_auth
from hermes_cli.auth import PROVIDER_REGISTRY, resolve_api_key_provider_credentials
from hermes_cli.model_setup_flows import _api_key_provider_model_list


@pytest.fixture(autouse=True)
def _clear_mistral_env(monkeypatch):
    for key in ("MISTRAL_API_KEY", "MISTRAL_BASE_URL"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def profile():
    found = providers.get_provider_profile("mistral")
    assert found is not None
    return found


@pytest.fixture
def offline(monkeypatch, profile):
    monkeypatch.setattr(type(profile), "fetch_models", lambda self, **_: None)
    monkeypatch.setattr("agent.models_dev.list_agentic_models", lambda *_: [])


@pytest.mark.parametrize("name", ["mistral", "mistralai", "mistral-ai"])
def test_name_and_aliases_resolve_to_the_provider(name):
    from hermes_cli.providers import resolve_provider_full

    assert models.normalize_provider(name) == "mistral"
    pdef = resolve_provider_full(name, {}, [])
    assert pdef is not None and pdef.id == "mistral"


def test_key_resolves_to_the_direct_endpoint(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    creds = resolve_api_key_provider_credentials("mistral")
    assert (creds["api_key"], creds["base_url"]) == ("test-key", "https://api.mistral.ai/v1")


def test_base_url_override(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setenv("MISTRAL_BASE_URL", "https://mistral.example.invalid/v1")
    assert resolve_api_key_provider_credentials("mistral")["base_url"] == "https://mistral.example.invalid/v1"


def _setup_models(profile) -> list[str]:
    return list(_api_key_provider_model_list(
        "mistral", PROVIDER_REGISTRY["mistral"], "test-key", "MISTRAL_API_KEY", profile.base_url))


def test_picker_and_setup_offer_the_curated_models_offline(monkeypatch, offline, profile):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    curated = list(profile.fallback_models)

    assert curated
    assert list(models.provider_model_ids("mistral")) == curated
    assert _setup_models(profile) == curated


def test_curated_models_lead_the_models_dev_list_in_setup(monkeypatch, offline, profile):
    monkeypatch.setattr("agent.models_dev.list_agentic_models", lambda *_: ["registry-only-model"])

    assert _setup_models(profile) == [*profile.fallback_models, "registry-only-model"]


@pytest.mark.parametrize("render", [status_auth._render_api_keys, status_auth._render_apikey_providers])
def test_both_status_views_report_the_key(monkeypatch, capsys, render):
    def row() -> str:
        render(SimpleNamespace(config={}, show_all=False))
        return next(line for line in capsys.readouterr().out.splitlines() if "Mistral AI" in line)

    unset = row()
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    configured = row()
    assert "✗" in unset or "not" in unset
    assert "✓" in configured and "not configured" not in configured
