"""Novita's picker and setup catalogs merge live /models with the curated floor."""

from types import SimpleNamespace

from hermes_cli import models


def test_novita_picker_merges_live_with_curated_floor(monkeypatch):
    curated = list(models.static_catalog("novita"))
    probes = []
    monkeypatch.setattr(models, "_get_model_config_dict", dict)
    monkeypatch.setattr(models, "_api_key_credentials",
                        lambda normalized: ("sk-test", "https://api.novita.ai/openai/v1"))

    def fake_fetch(api_key, base_url, **kwargs):
        probes.append((api_key, base_url))
        return ["live-only", curated[0].upper()]

    monkeypatch.setattr(models, "fetch_api_models", fake_fetch)
    catalog = models.provider_model_ids("novita", force_refresh=True)
    assert probes == [("sk-test", "https://api.novita.ai/openai/v1")]
    assert catalog[0] == "live-only"
    keys = {models._model_dedup_key(m) for m in catalog}
    assert {models._model_dedup_key(m) for m in curated}.issubset(keys)
    assert len(catalog) == len(keys)
    assert catalog.count(curated[0].upper()) == 1


def test_novita_picker_degraded_probe_serves_curated_floor(monkeypatch):
    monkeypatch.setattr(models, "_get_model_config_dict", dict)
    monkeypatch.setattr(models, "_api_key_credentials", lambda normalized: ("", ""))
    catalog = models.provider_model_ids("novita")
    assert isinstance(catalog, models.CuratedFallbackModels)
    assert set(catalog) == set(models.static_catalog("novita"))


def test_novita_curated_floor_matches_plugin_fallback():
    from providers import get_provider_profile

    assert set(get_provider_profile("novita").fallback_models) == set(models.static_catalog("novita"))


def test_novita_setup_merges_live_with_curated_floor(monkeypatch):
    from hermes_cli.model_setup_flows import _novita_models

    curated = list(models.static_catalog("novita"))
    monkeypatch.setattr(models, "fetch_api_models",
                        lambda api_key, base_url, **kwargs: ["live-only", curated[0].upper()])
    merged = _novita_models(SimpleNamespace(name="NovitaAI"), curated, "sk-test",
                            "https://api.novita.ai/openai/v1")
    assert merged[0] == "live-only"
    keys = {models._model_dedup_key(m) for m in merged}
    assert {models._model_dedup_key(m) for m in curated}.issubset(keys)
    assert len(merged) == len(keys)


def test_configured_relay_probes_relay_not_vendor(monkeypatch):
    import providers

    relay = "https://relay.example/v1"
    calls = []

    class RelayProfile:
        auth_type = "api_key"
        fallback_models = []

        def fetch_models(self, api_key=None, base_url=None):
            calls.append((api_key, base_url))
            return ["relay-only-model"]

    def sentinel(*args, **kwargs):
        raise AssertionError("vendor host touched")

    monkeypatch.setattr(models, "_get_model_config_dict",
                        lambda: {"provider": "novita", "base_url": relay})
    monkeypatch.setattr(models, "_api_key_credentials",
                        lambda normalized: ("sk-test", "https://api.novita.ai/openai/v1"))
    monkeypatch.setitem(models._PROVIDER_CATALOG_FETCHERS, "novita", sentinel)
    monkeypatch.setattr(models, "_profile_live_catalog", sentinel)
    monkeypatch.setattr(models, "fetch_api_models", sentinel)
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: RelayProfile())
    assert models.provider_model_ids("novita", force_refresh=True) == ["relay-only-model"]
    assert calls == [("sk-test", relay)]
