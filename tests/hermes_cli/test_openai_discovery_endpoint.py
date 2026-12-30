"""Discovery honors ``model.base_url`` and cache identity tracks the endpoint.

Coatue data-residency report, issues 3 and 4: with
``model.base_url: https://us.api.openai.com/v1`` in config and
``$OPENAI_BASE_URL`` unset, model discovery probed ``api.openai.com`` (the
wrong endpoint) and the catalog-cache fingerprint did not change when the
configured endpoint changed, so ``hermes config set model.base_url ...``
kept serving the stale cached catalog. Regional hosts also bypassed the
curated intersection, flooding the picker with whisper/tts/embedding rows.

Contracts pinned here:
  1. ``_openai_discovery_base_url()`` resolves config ``model.base_url``
     (when the configured provider matches) → ``$OPENAI_BASE_URL`` → default.
  2. ``_credential_fingerprint()`` changes when the effective configured
     endpoint changes.
  3. Official OpenAI hosts (canonical + regional) all get the curated∩live
     intersection; custom proxies keep the verbatim live list.
"""

from __future__ import annotations

from unittest.mock import patch as mock_patch

import pytest

from hermes_cli import models as models_mod


def _cfg(base_url: str | None, provider: str = "openai-api"):
    cfg = {"provider": provider}
    if base_url is not None:
        cfg["base_url"] = base_url
    return cfg


class TestDiscoveryBaseUrl:
    def test_config_base_url_wins_when_env_unset(self, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        with mock_patch.object(
            models_mod,
            "_get_model_config_dict",
            return_value=_cfg("https://us.api.openai.com/v1"),
        ):
            assert (
                models_mod._openai_discovery_base_url("openai-api")
                == "https://us.api.openai.com/v1"
            )

    def test_env_wins_over_config(self, monkeypatch):
        monkeypatch.setenv("OPENAI_BASE_URL", "https://eu.api.openai.com/v1")
        with mock_patch.object(
            models_mod,
            "_get_model_config_dict",
            return_value=_cfg("https://us.api.openai.com/v1"),
        ):
            assert (
                models_mod._openai_discovery_base_url("openai-api")
                == "https://eu.api.openai.com/v1"
            )

    def test_config_ignored_when_provider_differs(self, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        with mock_patch.object(
            models_mod,
            "_get_model_config_dict",
            return_value=_cfg("https://proxy.test/v1", provider="openrouter"),
        ):
            assert (
                models_mod._openai_discovery_base_url("openai-api")
                == "https://api.openai.com/v1"
            )

    def test_default_when_nothing_configured(self, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        with mock_patch.object(
            models_mod, "_get_model_config_dict", return_value=_cfg(None)
        ):
            assert (
                models_mod._openai_discovery_base_url("openai-api")
                == "https://api.openai.com/v1"
            )


class TestFingerprintTracksEndpoint:
    def test_config_endpoint_change_changes_fingerprint(self, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        with mock_patch.object(
            models_mod,
            "_get_model_config_dict",
            return_value=_cfg("https://us.api.openai.com/v1"),
        ):
            fp_us = models_mod._credential_fingerprint("openai-api")
        with mock_patch.object(
            models_mod,
            "_get_model_config_dict",
            return_value=_cfg("https://eu.api.openai.com/v1"),
        ):
            fp_eu = models_mod._credential_fingerprint("openai-api")
        assert fp_us != fp_eu

    def test_unrelated_provider_fingerprint_stable_across_openai_config(self, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        with mock_patch.object(
            models_mod,
            "_get_model_config_dict",
            return_value=_cfg("https://us.api.openai.com/v1"),
        ):
            fp_a = models_mod._credential_fingerprint("openrouter")
        with mock_patch.object(
            models_mod,
            "_get_model_config_dict",
            return_value=_cfg("https://eu.api.openai.com/v1"),
        ):
            fp_b = models_mod._credential_fingerprint("openrouter")
        assert fp_a == fp_b


class TestRegionalCatalogFiltering:
    _RAW_DUMP = [
        "gpt-5.6-terra",
        "whisper-1",
        "tts-1",
        "text-embedding-ada-002",
    ]

    @pytest.mark.parametrize(
        "base",
        [
            "https://api.openai.com/v1",
            "https://us.api.openai.com/v1",
        ],
    )
    def test_official_hosts_intersect_with_curated(self, monkeypatch, base):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_BASE_URL", base)
        curated = models_mod._PROVIDER_MODELS["openai-api"][0]
        with mock_patch.object(
            models_mod, "fetch_api_models", return_value=[curated, *self._RAW_DUMP]
        ):
            ids = models_mod.provider_model_ids("openai-api", force_refresh=True)
        assert "whisper-1" not in ids
        assert "tts-1" not in ids
        assert "text-embedding-ada-002" not in ids
        assert curated in ids

    def test_custom_proxy_keeps_live_list_verbatim(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.corp.test/v1")
        with mock_patch.object(
            models_mod, "fetch_api_models", return_value=list(self._RAW_DUMP)
        ):
            ids = models_mod.provider_model_ids("openai-api", force_refresh=True)
        assert ids == self._RAW_DUMP


@pytest.mark.parametrize("provider", ["openai", "openai-api"])
@pytest.mark.parametrize("base", ["https://api.openai.com/v1", "https://eu.api.openai.com/v1"])
@pytest.mark.parametrize("advertised", [False, True])
def test_official_openai_picker_requires_live_discovery_for_astra63(monkeypatch, provider, base, advertised):
    model = "gpt-6.3-astra"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", base)
    curated = models_mod.static_catalog(provider)
    assert model not in curated
    live = [curated[0], "text-embedding-ada-002", "gpt-6.3-astra-900k",
            "gpt-6.3-astra-healthcare", *([model] if advertised else [])]
    with mock_patch.object(models_mod, "fetch_api_models", return_value=live):
        ids = models_mod.provider_model_ids(provider, force_refresh=True)
    assert ids == [curated[0], *([model] if advertised else [])]


@pytest.mark.parametrize("provider", ["openai", "openai-api"])
def test_custom_openai_proxy_retains_astra63_variants(monkeypatch, provider):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.corp.test/v1")
    live = ["gpt-6.3-astra", "gpt-6.3-astra-900k", "gpt-6.3-astra-healthcare"]
    with mock_patch.object(models_mod, "fetch_api_models", return_value=live):
        assert models_mod.provider_model_ids(provider, force_refresh=True) == live


def test_astra63_reaches_shared_model_options_payload(monkeypatch):
    """Desktop, TUI and dashboard consume the same refreshed picker payload."""
    from hermes_cli.inventory import build_model_options_payload, load_picker_context

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = "gpt-6.3-astra"
    live = ["gpt-4o", model, "gpt-6.3-astra-900k", "gpt-6.3-astra-healthcare", "whisper-1"]
    with mock_patch.object(models_mod, "fetch_api_models", return_value=live), \
         mock_patch("agent.models_dev.fetch_models_dev", return_value={}), \
         mock_patch("hermes_cli.inventory._apply_usage"), \
         mock_patch("hermes_cli.inventory._apply_limits"):
        payload = build_model_options_payload(load_picker_context(), refresh=True)

    row = next(row for row in payload["providers"] if row["slug"] == "openai-api")
    assert row["models"] == ["gpt-4o", model]


@pytest.mark.parametrize("provider", ["openai", "openai-api"])
@pytest.mark.parametrize("route,where,shown", [
    ("https://proxy.example.test/v1", "row", True),
    ("https://proxy.example.test/v1", "named", True),
    ("https://proxy.example.test/v1", "session", True),
    ("https://api.openai.com/v1", "session", False),
    ("", "row", False),  # no route known: the official discovery endpoint decides
])
def test_saved_astra63_follows_the_selected_route(monkeypatch, provider, route, where, shown):
    """A saved gpt-6.3-astra stays in the picker on an OpenAI-compatible proxy, while an official
    host without a verified listing hides it, for both the live row and the no-credentials row."""
    from hermes_cli.inventory import ConfigContext, _append_unconfigured_rows
    from hermes_cli.model_switch_providers import _finalize_picker_rows

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    model = "gpt-6.3-astra"
    row = {"slug": provider, "is_current": True, "models": ["gpt-4o"], "total_models": 1,
           "api_url": route if where == "row" else None}
    named = {provider: {"base_url": route}} if where == "named" else {}
    session = route if where == "session" else ""
    assert (model in _finalize_picker_rows([row], named, model, session)[0]["models"]) is shown
    if where != "row" and provider == "openai-api":  # legacy "openai" has no canonical skeleton row
        ctx = ConfigContext(provider, model, session, named, [])
        assert (_append_unconfigured_rows([], ctx, current_only=True)[0]["models"] == [model]) is shown
