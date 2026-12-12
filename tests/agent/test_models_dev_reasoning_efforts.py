"""models.dev ``reasoning_options`` as the default effort vocabulary source.

Hermes already caches the models.dev registry for context windows and pricing,
but discarded each route's published effort vocabulary, so the picker offered
the full internal ladder (``ultra`` included) for catalogued models whose
route serves only a subset — e.g. ``hy4`` on opencode-go, which publishes
``[none, high]``. These tests pin the contract added for that: the catalog
entry for the route's own provider is read cache-only below the user's
explicit declaration and above the generic fallback; routing aggregators
(OpenRouter) keep their live-catalog send-path clamp and are not filtered
from the static snapshot (#90412).
"""

from __future__ import annotations

import time
from unittest.mock import patch

import agent.models_dev as md
from agent.models_dev import (
    ModelCapabilities,
    _extract_reasoning_efforts,
    fetch_models_dev,
    get_model_capabilities,
)
from agent.reasoning_effort import (
    catalog_route_efforts,
    explicit_route_efforts,
    offered_effort_levels,
    route_supported_efforts,
    route_effort,
)

HY4_REGISTRY = {
    "opencode-go": {
        "id": "opencode-go",
        "models": {
            "hy4": {
                "id": "hy4",
                "reasoning": True,
                "tool_call": True,
                "reasoning_options": [{"type": "effort", "values": ["none", "high"]}],
                "limit": {"context": 1048576, "input": 983040, "output": 65536},
            },
            "muse-ember-1.1-free": {
                "id": "muse-ember-1.1-free",
                "reasoning": True,
                "tool_call": True,
                "reasoning_options": [
                    {"type": "effort", "values": ["minimal", "low", "medium", "high", "xhigh", "max"]}
                ],
                "limit": {"context": 1048576, "output": 270000},
            },
            "toggle-only": {
                "id": "toggle-only",
                "reasoning": True,
                "tool_call": True,
                "reasoning_options": [{"type": "toggle"}],
                "limit": {"context": 131072, "output": 8192},
            },
            "budget-only": {
                "id": "budget-only",
                "reasoning": True,
                "tool_call": True,
                "reasoning_options": [{"type": "budget_tokens", "min": 1024, "max": 63999}],
                "limit": {"context": 200000, "output": 64000},
            },
            "no-options": {
                "id": "no-options",
                "reasoning": True,
                "tool_call": True,
                "limit": {"context": 131072, "output": 8192},
            },
        },
    },
    "nvidia": {
        "id": "nvidia",
        "models": {
            "z-ai/glm-5.3-flash": {
                "id": "z-ai/glm-5.3-flash",
                "reasoning": True,
                "tool_call": True,
                "reasoning_options": [{"type": "effort", "values": ["low", "high", "max"]}],
                "limit": {"context": 1000000, "output": 384000},
            },
        },
    },
    "openrouter": {
        "id": "openrouter",
        "models": {
            "meta/muse-ember-1.1:free": {
                "id": "meta/muse-ember-1.1:free",
                "reasoning": True,
                "tool_call": True,
                "reasoning_options": [
                    {"type": "effort", "values": ["minimal", "low", "medium", "high", "xhigh", "max"]}
                ],
                "limit": {"context": 1048576, "output": 270000},
            },
        },
    },
}


def _seed_cache(monkeypatch, registry):
    """Serve ``registry`` from the in-memory cache (hot path, no network/disk)."""
    monkeypatch.setattr(md, "_models_dev_cache", registry)
    monkeypatch.setattr(md, "_models_dev_cache_time", time.time())


class TestExtractReasoningEfforts:
    def test_picks_the_effort_entry(self):
        assert _extract_reasoning_efforts(
            {"reasoning_options": [{"type": "effort", "values": ["none", "high"]}]}
        ) == ("none", "high")

    def test_toggle_only_yields_no_levels(self):
        assert _extract_reasoning_efforts({"reasoning_options": [{"type": "toggle"}]}) == ()

    def test_budget_only_yields_no_levels(self):
        assert _extract_reasoning_efforts(
            {"reasoning_options": [{"type": "budget_tokens", "min": 1024, "max": 63999}]}
        ) == ()

    def test_mixed_entries_read_the_effort_entry(self):
        assert _extract_reasoning_efforts(
            {"reasoning_options": [
                {"type": "toggle"},
                {"type": "effort", "values": ["low", "high", "max"]},
            ]}
        ) == ("low", "high", "max")

    def test_missing_or_malformed_yields_no_levels(self):
        assert _extract_reasoning_efforts({}) == ()
        assert _extract_reasoning_efforts({"reasoning_options": "none,high"}) == ()
        assert _extract_reasoning_efforts({"reasoning_options": [{"type": "effort"}]}) == ()
        assert _extract_reasoning_efforts(None) == ()

    def test_values_are_lowercased_and_deduped_raw(self):
        """Raw layer keeps out-of-vocabulary names; wire normalization drops them later."""
        assert _extract_reasoning_efforts(
            {"reasoning_options": [{"type": "effort", "values": ["High", "high", "ultra", "default"]}]}
        ) == ("high", "ultra", "default")


class TestCapabilitiesCarryCatalogEfforts:
    def test_get_model_capabilities_exposes_reasoning_options(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        caps = get_model_capabilities("opencode-go", "hy4", allow_network=False)
        assert caps is not None
        assert caps.reasoning_efforts == ("none", "high")

    def test_toggle_only_model_reports_no_efforts(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        caps = get_model_capabilities("opencode-go", "toggle-only", allow_network=False)
        assert caps is not None
        assert caps.reasoning_efforts == ()


class TestCatalogRouteEfforts:
    def test_hy4_resolves_to_its_published_levels(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("opencode-go", "hy4") == ("none", "high")
        assert explicit_route_efforts("opencode-go", "hy4") == ("none", "high")
        assert route_supported_efforts("opencode-go", "hy4") == ("none", "high")

    def test_picker_never_offers_levels_the_catalog_does_not_list(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        offered = offered_effort_levels("opencode-go", "hy4")
        assert offered == ("none", "high")
        assert "ultra" not in offered and "max" not in offered

    def test_muse_ember_offers_max_never_ultra(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        offered = offered_effort_levels("opencode-go", "muse-ember-1.1-free")
        assert "max" in offered
        assert "ultra" not in offered
        assert "none" in offered

    def test_effort_entry_without_none_still_disables(self, monkeypatch):
        """``none`` is the Thinking-off switch prepended above the wire list."""
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("nvidia", "z-ai/glm-5.3-flash") == ("none", "low", "high", "max")

    def test_unlisted_request_clamps_to_the_catalog(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert route_effort("max", "opencode-go", "hy4") == "high"
        assert route_effort("ultra", "opencode-go", "hy4") == "high"
        assert route_effort("high", "opencode-go", "hy4") == "high"

    def test_toggle_budget_and_silent_entries_stay_generic(self, monkeypatch):
        """No effort vocabulary in the catalog → fail open to the generic set."""
        _seed_cache(monkeypatch, HY4_REGISTRY)
        for model in ("toggle-only", "budget-only", "no-options"):
            assert catalog_route_efforts("opencode-go", model) == (), model
            assert explicit_route_efforts("opencode-go", model) == (), model

    def test_routing_aggregator_is_excluded(self, monkeypatch):
        """OpenRouter keeps its live-catalog clamp; the static snapshot must not filter it."""
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("openrouter", "meta/muse-ember-1.1:free") == ()
        assert explicit_route_efforts("openrouter", "meta/muse-ember-1.1:free") == ()

    def test_unknown_provider_stays_generic(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("nous", "deepseek/deepseek-v4-pro") == ()
        assert explicit_route_efforts("nous", "deepseek/deepseek-v4-pro") == ()

    def test_cold_cache_never_blocks_or_breaks(self, monkeypatch):
        """allow_network=False: an empty cache yields () and offers the full ladder."""
        monkeypatch.setattr(md, "_models_dev_cache", {})
        monkeypatch.setattr(md, "_models_dev_cache_time", 0)
        with patch("agent.models_dev.requests.get") as mock_get:
            assert catalog_route_efforts("opencode-go", "hy4") == ()
            mock_get.assert_not_called()

    def test_custom_provider_never_reads_the_catalog(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("custom", "hy4") == ()

    def test_user_declaration_outranks_the_catalog(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        config = {
            "providers": {
                "my-relay": {
                    "base_url": "http://127.0.0.1:8080/v1",
                    "models": {"hy4": {"reasoning_efforts": ["low", "high", "xhigh"]}},
                }
            }
        }
        # The user declaration names none either — the toggle switch is prepended,
        # and the catalog's [none, high] must not replace the user's wider list.
        assert explicit_route_efforts("my-relay", "hy4", "http://127.0.0.1:8080/v1", config) == (
            "none", "low", "high", "xhigh",
        )


class TestInventoryCarriesCatalogEfforts:
    def test_catalog_levels_reach_the_picker_payload(self, monkeypatch):
        """inventory._apply_capabilities forwards explicit_route_efforts verbatim."""
        import hermes_cli.inventory as inv
        import hermes_cli.models as models_mod

        monkeypatch.setattr(models_mod, "model_supports_fast_mode", lambda model: False)
        _seed_cache(monkeypatch, HY4_REGISTRY)
        rows = [{
            "slug": "opencode-go",
            "models": ["hy4", "toggle-only"],
        }]
        inv._apply_capabilities(rows)
        caps = rows[0]["capabilities"]
        assert caps["hy4"]["reasoning_efforts"] == ["none", "high"]
        assert "reasoning_efforts" not in caps["toggle-only"]
        assert "supported_efforts" not in caps["hy4"]
