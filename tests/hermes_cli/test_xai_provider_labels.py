"""Regression tests for xAI provider label disambiguation."""

from types import SimpleNamespace

from hermes_cli import providers
from hermes_cli.providers import get_label


def test_xai_oauth_provider_label_is_not_collapsed_to_api_key_label():
    """The model picker must distinguish xAI API-key and OAuth providers."""
    assert get_label("xai-oauth") != get_label("xai")
    assert get_label("grok-oauth") == get_label("xai-oauth")


def test_xai_label_falls_back_to_xai_offline_without_overriding_catalog(monkeypatch):
    """Offline fallback returns 'xAI', while live catalog names stay intact."""
    monkeypatch.setattr(providers, "get_provider", lambda _name: None)
    assert get_label("xai") == "xAI"

    monkeypatch.setattr(providers, "get_provider", lambda _name: SimpleNamespace(name="SpaceXSI"))
    assert get_label("xai") == "SpaceXSI"


