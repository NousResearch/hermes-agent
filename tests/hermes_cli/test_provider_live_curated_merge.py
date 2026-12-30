"""Tests for live+curated merge in the generic profile-based provider path.

Guards the provider-specific catalog contracts:

* #46850 — when a provider's live /v1/models endpoint returns a stale or
  incomplete list, the static curated models from ``_PROVIDER_MODELS`` must
  still appear in the merged result (nothing is dropped).
* #46309 / #49129 — merge policy is per-provider. Single providers
  (kimi, zai) stay **curated-first** so a deliberately surfaced newest model
  leads even when the live API lags. OpenCode Zen/Go use their authenticated
  account catalog alone so disabled models cannot reappear (#163426).
"""

from unittest.mock import MagicMock, patch

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from hermes_cli.models import (
    _LIVE_FIRST_PICKER_PROVIDERS,
    provider_model_ids,
)

class TestGenericProviderLiveCuratedMerge:
    """provider_model_ids merges live + curated for generic api_key providers."""

    def _make_profile(self, models=None):
        """Create a minimal mock provider profile."""
        p = MagicMock()
        p.auth_type = "api_key"
        p.base_url = "https://api.example.com/v1"
        p.fetch_models.return_value = models
        p.fallback_models = None
        return p

    def test_curated_first_for_single_provider(self):
        """Single providers (zai) stay curated-first; live-only appended."""
        assert "zai" not in _LIVE_FIRST_PICKER_PROVIDERS
        curated = ["glm-5.2", "glm-5.1", "glm-5"]  # authoritative-intent order
        # Live API lags AND surfaces a brand-new model not yet curated.
        live = ["glm-5", "glm-6-preview"]
        profile = self._make_profile(live)

        with (
            patch("providers.get_provider_profile", return_value=profile),
            patch(
                "hermes_cli.auth.resolve_api_key_provider_credentials",
                return_value={"api_key": "k", "base_url": ""},
            ),
            patch.dict("hermes_cli.models._PROVIDER_MODELS", {"zai": curated}),
        ):
            result = provider_model_ids("zai")

        # Curated entries lead (commit 658ac1d86, #46309).
        assert result[: len(curated)] == curated
        # Live-only entries (glm-6-preview) still surface, appended afterwards.
        assert "glm-6-preview" in result
        assert result.index("glm-6-preview") >= len(curated)
        # No duplicates for models present in both.
        assert result.count("glm-5") == 1

    def test_single_provider_keeps_live_and_curated_models(self):
        """Single providers retain the curated floor even when the live API lags."""
        live = ["a", "b"]
        # zai = curated-first
        with (
            patch("providers.get_provider_profile", return_value=self._make_profile(live)),
            patch(
                "hermes_cli.auth.resolve_api_key_provider_credentials",
                return_value={"api_key": "k", "base_url": ""},
            ),
            patch.dict("hermes_cli.models._PROVIDER_MODELS", {"zai": ["c", "b"]}),
        ):
            zai_result = set(provider_model_ids("zai"))
        assert {"a", "b", "c"} <= zai_result

    def test_opencode_go_merge_does_not_resurrect_delisted_model(self):
        """#95914 bug class, end-to-end through provider_model_ids with the REAL curated floor:
        the Go relay (GET /zen/go/v1/models) delisted ox-alpha-free 2026-09-09 but may keep LISTING
        it (#111749). Neither the live listing nor the curated floor may resurrect it, or the picker
        keeps offering a model that now 401s."""
        assert "opencode-go" in _LIVE_FIRST_PICKER_PROVIDERS
        live = ["deepseek-v4-flash", "kimi-k3", "omen-alpha", "ox-alpha-free"]

        with (
            patch("providers.get_provider_profile", return_value=self._make_profile(live)),
            patch(
                "hermes_cli.auth.resolve_api_key_provider_credentials",
                return_value={"api_key": "k", "base_url": ""},
            ),
        ):
            result = provider_model_ids("opencode-go")

        assert "ox-alpha-free" not in result
        assert {"deepseek-v4-flash", "kimi-k3", "omen-alpha"} <= set(result)

    def test_opencode_zen_merge_does_not_resurrect_retired_model(self):
        """#115496 bug class, end-to-end through provider_model_ids with the REAL curated floor:
        the Zen relay (GET /zen/v1/models) retired x-preview-f-free (the picker-facing id for Ox
        Alpha) 2026-09-19. The live-first merge must not resurrect it from the curated floor
        (models_catalog_static.py still lists it first), or the picker keeps offering a model that
        now 401s (REVERT-PROOF: a stale floor re-adds it and this fails)."""
        assert "opencode-zen" in _LIVE_FIRST_PICKER_PROVIDERS
        live = ["kimi-k3", "gpt-5.6-sol", "claude-opus-5"]  # current Zen relay (no x-preview-f-free)

        with (
            patch("providers.get_provider_profile", return_value=self._make_profile(live)),
            patch(
                "hermes_cli.auth.resolve_api_key_provider_credentials",
                return_value={"api_key": "k", "base_url": ""},
            ),
        ):
            result = provider_model_ids("opencode-zen")

        assert "x-preview-f-free" not in result
        assert {"kimi-k3", "gpt-5.6-sol", "claude-opus-5"} <= set(result)

    def test_opencode_zen_offline_catalog_drops_retired_model(self):
        """#115496 without a key: no live fetch, so provider_model_ids serves the curated floor merged
        with models.dev — both still carry the retired x-preview-f-free. The final rows must not."""
        with (
            patch("providers.get_provider_profile", return_value=self._make_profile(None)),
            patch(
                "hermes_cli.auth.resolve_api_key_provider_credentials",
                return_value={"api_key": "", "base_url": ""},
            ),
            patch("agent.models_dev.list_agentic_models", return_value=["x-preview-f-free", "kimi-k3"]),
        ):
            result = provider_model_ids("opencode-zen")

        assert "x-preview-f-free" not in result
        assert "kimi-k3" in result


@pytest.mark.parametrize("provider", sorted(_LIVE_FIRST_PICKER_PROVIDERS))
def test_opencode_account_catalog_excludes_disabled_models(monkeypatch, provider):
    """#163426, #178465: setup and the picker offer only what an authoritative live list still names."""
    import providers
    from providers.base import ProviderProfile
    from hermes_cli import model_setup_flows as flows, models

    requests = []
    allowed = ["account-model-b", "account-model-a"]

    class CatalogHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            payload = json.dumps({"data": [{"id": model} for model in allowed]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), CatalogHandler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    profile = ProviderProfile(name=provider, auth_type="api_key", base_url=base)
    monkeypatch.setitem(providers._REGISTRY, provider, profile)
    monkeypatch.setattr(models, "_api_key_credentials", lambda *_: ("synthetic-key", base))
    monkeypatch.setattr(models, "_get_model_config_dict", dict)
    curated = ["disabled-model", "account-model-a"]
    monkeypatch.setattr(models, "static_catalog", lambda *_: curated)
    monkeypatch.setattr(flows, "_models_dev_merged", lambda *_: curated)
    try:
        picker_rows = models.provider_model_ids(provider)
        setup_rows = flows._api_key_provider_model_list(
            provider, SimpleNamespace(name=provider), "synthetic-key", "", base)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)

    assert picker_rows == allowed
    assert setup_rows == allowed
    assert requests == [("/v1/models", "Bearer synthetic-key")] * 2


@pytest.mark.parametrize("provider", ["opencode-zen", "opencode-go"])
@pytest.mark.parametrize("live", [None, []])
def test_opencode_unavailable_catalog_preserves_fallback(monkeypatch, provider, live):
    from providers.base import ProviderProfile
    from hermes_cli import models

    profile = ProviderProfile(name=provider, fallback_models=("offline-model",))
    monkeypatch.setattr(profile, "fetch_models", lambda **_kwargs: live)

    rows = models.probe_profile_catalog(provider, profile, "synthetic-key", profile.base_url)

    assert rows == ["offline-model"]
    assert isinstance(rows, models.CuratedFallbackModels)
