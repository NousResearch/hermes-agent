"""``endpoint_catalog`` tells a client whether a custom row's list can prove a model is gone."""

import hermes_cli.providers as providers_mod
import pytest
from hermes_cli.model_switch import list_authenticated_providers

_URL = "http://127.0.0.1:9/v1"
_NAMED = {"lab": {"name": "Lab", "base_url": _URL, "default_model": "retired"}}
_CUSTOM = [{"name": "Lab", "base_url": _URL, "model": "retired"}]


@pytest.mark.parametrize(
    ("served", "max_models", "expected"),
    [
        (["a", "b"], None, True),
        (["a", "b"], 1, False),  # a cut list lacks models the endpoint does serve
        (None, None, False),  # unreachable: the row falls back to configured models
    ],
)
def test_bare_custom_row(monkeypatch, served, max_models, expected):
    row = _row(monkeypatch, served, {}, [], max_models)
    assert row["endpoint_catalog"] is expected


@pytest.mark.parametrize(("user_providers", "custom_providers"), [(_NAMED, []), ({}, _CUSTOM)])
@pytest.mark.parametrize("served", [["a", "b"], None])
def test_configured_endpoint_row(monkeypatch, user_providers, custom_providers, served):
    row = _row(monkeypatch, served, user_providers, custom_providers, None)
    assert row["endpoint_catalog"] is (served is not None)
    assert ("retired" in row["models"]) is (served is None)


def _row(monkeypatch, served, user_providers, custom_providers, max_models):
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr(providers_mod, "HERMES_OVERLAYS", {})
    monkeypatch.setattr("hermes_cli.models.cached_fetch_api_models", lambda *_a, **_kw: served)
    model = {} if user_providers or custom_providers else {
        "default": "retired", "provider": "custom", "base_url": _URL}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"model": model})
    rows = list_authenticated_providers(
        current_provider="xai", current_model="grok-4", user_providers=user_providers,
        custom_providers=custom_providers, max_models=max_models, probe_custom_providers=False)
    return next(row for row in rows if row.get("api_url") == _URL)
