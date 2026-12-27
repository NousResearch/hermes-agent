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
    _extract_reasoning_efforts,
    _extract_reasoning_options,
    get_model_capabilities,
)
from agent.reasoning_effort import (
    catalog_route_efforts,
    clamp_chat_reasoning,
    explicit_route_efforts,
    offered_effort_levels,
    route_effort,
    route_supported_efforts,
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
            "json-null": {
                "id": "json-null",
                "reasoning": True,
                "reasoning_options": [{"type": "effort", "values": ["low", None, "high"]}],
            },
            "string-null": {
                "id": "string-null",
                "reasoning": True,
                "reasoning_options": [{"type": "effort", "values": ["low", "null", "high"]}],
            },
            "deepseek-v4-pro": {
                "id": "deepseek-v4-pro",
                "reasoning": True,
                "reasoning_options": [{"type": "effort", "values": ["none", "high"]}],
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

    def test_missing_or_malformed_means_unknown(self):
        assert _extract_reasoning_efforts({}) is None
        assert _extract_reasoning_efforts({"reasoning_options": "none,high"}) is None
        assert _extract_reasoning_efforts({"reasoning_options": [{"type": "effort"}]}) is None
        assert _extract_reasoning_efforts(None) is None

    def test_disable_requires_an_explicit_mechanism(self):
        assert _extract_reasoning_options(
            {"reasoning_options": [{"type": "effort", "values": ["low", "high"]}]}
        ) == (("low", "high"), False)
        assert _extract_reasoning_options(
            {"reasoning_options": [{"type": "toggle"}, {"type": "effort", "values": ["low", "high"]}]}
        ) == (("low", "high"), True)
        assert _extract_reasoning_options(
            {"reasoning_options": [{"type": "effort", "values": ["low", None, "high"]}]}
        ) == (("low", "high"), True)
        assert _extract_reasoning_options(
            {"reasoning_options": [{"type": "effort", "values": ["low", "null", "high"]}]}
        ) == (("low", "null", "high"), True)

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
        assert caps.can_disable_reasoning is True

    def test_toggle_only_model_reports_no_efforts(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        caps = get_model_capabilities("opencode-go", "toggle-only", allow_network=False)
        assert caps is not None
        assert caps.reasoning_efforts == ()
        assert caps.can_disable_reasoning is True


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

    def test_muse_ember_offers_max_never_ultra_or_an_invented_off(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        offered = offered_effort_levels("opencode-go", "muse-ember-1.1-free")
        assert "max" in offered
        assert "ultra" not in offered
        assert "none" not in offered

    def test_effort_entry_without_none_does_not_invent_disable(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("nvidia", "z-ai/glm-5.3-flash") == ("low", "high", "max")
        assert "none" not in offered_effort_levels("nvidia", "z-ai/glm-5.3-flash")

    def test_unlisted_request_clamps_to_the_catalog(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert route_effort("max", "opencode-go", "hy4") == "high"
        assert route_effort("ultra", "opencode-go", "hy4") == "high"
        assert route_effort("high", "opencode-go", "hy4") == "high"

    def test_toggle_only_has_only_the_declared_disable(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("opencode-go", "toggle-only") == ("none",)
        assert offered_effort_levels("opencode-go", "toggle-only") == ("none",)
        assert route_effort("high", "opencode-go", "toggle-only") is None
        assert route_effort("none", "opencode-go", "toggle-only") == "none"

    def test_budget_only_has_no_effort_controls(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("opencode-go", "budget-only") == ()
        assert explicit_route_efforts("opencode-go", "budget-only") == ()
        assert offered_effort_levels("opencode-go", "budget-only") == ()
        assert route_effort("high", "opencode-go", "budget-only") is None
        assert route_effort("none", "opencode-go", "budget-only") is None

    def test_absent_options_keep_the_generic_fallback(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("opencode-go", "no-options") is None
        assert explicit_route_efforts("opencode-go", "no-options") is None
        assert offered_effort_levels("opencode-go", "no-options") == (
            "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
        )

    def test_json_and_string_null_are_explicit_disable_values(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        for model in ("json-null", "string-null"):
            assert catalog_route_efforts("opencode-go", model) == ("none", "low", "high")

    def test_routing_aggregator_is_excluded(self, monkeypatch):
        """OpenRouter keeps its live-catalog clamp; the static snapshot must not filter it."""
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("openrouter", "meta/muse-ember-1.1:free") is None
        assert explicit_route_efforts("openrouter", "meta/muse-ember-1.1:free") is None

    def test_unknown_provider_stays_generic(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("nous", "deepseek/deepseek-v4-pro") is None
        assert explicit_route_efforts("nous", "deepseek/deepseek-v4-pro") is None

    def test_cold_cache_never_blocks_or_breaks(self, monkeypatch):
        """allow_network=False: an empty cache means unknown and offers the full ladder."""
        monkeypatch.setattr(md, "_models_dev_cache", {})
        monkeypatch.setattr(md, "_models_dev_cache_time", 0)
        with patch("agent.models_dev.requests.get") as mock_get:
            assert catalog_route_efforts("opencode-go", "hy4") is None
            mock_get.assert_not_called()

    def test_custom_provider_never_reads_the_catalog(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        assert catalog_route_efforts("custom", "hy4") is None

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


class TestDeclaredReasoningConfigClamp:
    def test_toggle_and_budget_routes_omit_graded_effort(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        for model in ("toggle-only", "budget-only"):
            assert clamp_chat_reasoning(
                {"enabled": True, "effort": "high"}, model, None, provider="opencode-go",
            ) is None

    def test_only_toggle_route_preserves_disable(self, monkeypatch):
        _seed_cache(monkeypatch, HY4_REGISTRY)
        disabled = {"enabled": False, "effort": "none"}
        assert clamp_chat_reasoning(disabled, "toggle-only", None, provider="opencode-go") == disabled
        assert clamp_chat_reasoning(disabled, "budget-only", None, provider="opencode-go") is None


class TestChatCompletionsSendPath:
    def test_unprofiled_request_uses_the_actual_provider_catalog(self, monkeypatch):
        from agent.transports import get_transport

        _seed_cache(monkeypatch, HY4_REGISTRY)
        kwargs = get_transport("chat_completions").build_kwargs(
            model="hy4",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[],
            provider_name="opencode-go",
            base_url="https://opencode.ai/zen/go/v1",
            reasoning_config={"enabled": True, "effort": "ultra"},
            supports_reasoning=True,
        )
        assert kwargs["extra_body"]["reasoning"] == {"enabled": True, "effort": "high"}

    def test_registered_profile_request_uses_its_own_provider_catalog(self, monkeypatch):
        from agent.transports import get_transport
        from providers import get_provider_profile

        _seed_cache(monkeypatch, HY4_REGISTRY)
        profile = get_provider_profile("opencode-go")
        kwargs = get_transport("chat_completions").build_kwargs(
            model="deepseek-v4-pro",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[],
            provider_profile=profile,
            base_url=profile.base_url,
            reasoning_config={"enabled": True, "effort": "ultra"},
            supports_reasoning=True,
        )
        assert kwargs["reasoning_effort"] == "high"

    def test_no_graded_declaration_does_not_fall_back_to_medium(self, monkeypatch):
        from agent.transports import get_transport

        _seed_cache(monkeypatch, HY4_REGISTRY)
        for model in ("toggle-only", "budget-only"):
            kwargs = get_transport("chat_completions").build_kwargs(
                model=model,
                messages=[{"role": "user", "content": "Hi"}],
                tools=[],
                provider_name="opencode-go",
                base_url="https://opencode.ai/zen/go/v1",
                reasoning_config={"enabled": True, "effort": "high"},
                supports_reasoning=True,
            )
            assert "reasoning" not in kwargs.get("extra_body", {})


class TestInventoryCarriesCatalogEfforts:
    def test_catalog_levels_reach_the_picker_payload(self, monkeypatch):
        """inventory._apply_capabilities forwards explicit_route_efforts verbatim."""
        import hermes_cli.inventory as inv
        import hermes_cli.models as models_mod

        monkeypatch.setattr(models_mod, "model_supports_fast_mode", lambda model: False)
        _seed_cache(monkeypatch, HY4_REGISTRY)
        rows = [{
            "slug": "opencode-go",
            "models": ["hy4", "muse-ember-1.1-free", "toggle-only", "budget-only", "no-options"],
        }]
        inv._apply_capabilities(rows)
        caps = rows[0]["capabilities"]
        assert caps["hy4"]["reasoning_efforts"] == ["none", "high"]
        assert caps["hy4"]["can_disable_reasoning"] is True
        assert "none" not in caps["muse-ember-1.1-free"]["reasoning_efforts"]
        assert caps["muse-ember-1.1-free"]["can_disable_reasoning"] is False
        assert caps["toggle-only"]["reasoning_efforts"] == ["none"]
        assert caps["toggle-only"]["can_disable_reasoning"] is True
        assert caps["budget-only"]["reasoning_efforts"] == []
        assert caps["budget-only"]["can_disable_reasoning"] is False
        assert "reasoning_efforts" not in caps["no-options"]
        assert "supported_efforts" not in caps["hy4"]
