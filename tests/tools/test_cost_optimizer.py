"""Tests for cost_optimizer tool."""

import json
import pytest


class TestCostOptimizer:
    def test_check_requirements(self):
        from tools.cost_optimizer import check_cost_optimizer_requirements
        assert check_cost_optimizer_requirements() is True

    def test_compare_all_models(self):
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer()
        data = json.loads(output)
        assert data["success"] is True
        assert "comparison" in data
        assert len(data["comparison"]) >= 4
        assert "summary" in data

    def test_single_model_analysis(self):
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer(model="gpt-4o", input_tokens=5000, output_tokens=2000)
        data = json.loads(output)
        assert data["success"] is True
        assert data["analysis"]["model"] == "gpt-4o"
        assert data["analysis"]["costs"]["total_cost"] > 0

    def test_single_model_with_alternatives(self):
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer(model="claude-sonnet-4-6")
        data = json.loads(output)
        assert data["success"] is True
        assert "alternatives" in data
        assert len(data["alternatives"]) >= 1

    def test_with_provider_filter(self):
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer(provider="google")
        data = json.loads(output)
        assert data["success"] is True
        assert "comparison" in data
        for entry in data["comparison"]:
            assert entry["provider"] == "google"

    def test_unknown_model(self):
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer(model="fake-model-v1")
        data = json.loads(output)
        assert data["success"] is False

    def test_different_token_counts(self):
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer(model="gemini-2.5-flash", input_tokens=100000, output_tokens=50000)
        data = json.loads(output)
        assert data["success"] is True
        cost = data["analysis"]["costs"]["total_cost"]
        assert cost > 0.01

    def test_cheapest_identified(self):
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer()
        data = json.loads(output)
        assert data["summary"]["cheapest"]["cost"] <= data["summary"]["most_expensive"]["cost"]
        assert data["summary"]["cost_ratio"] >= 1

    def test_recommendation_present(self):
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer(model="gpt-4o")
        data = json.loads(output)
        assert data["success"] is True
        assert "recommendation" in data

    def test_negative_input_tokens_clamped(self):
        """Negative token counts should be clamped to zero."""
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer(model="gpt-4o", input_tokens=-100, output_tokens=-50)
        data = json.loads(output)
        assert data["success"] is True
        assert data["analysis"]["costs"]["total_cost"] == 0

    def test_zero_tokens(self):
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer(model="gpt-4o", input_tokens=0, output_tokens=0)
        data = json.loads(output)
        assert data["success"] is True
        assert data["analysis"]["costs"]["total_cost"] == 0

    def test_non_numeric_tokens_clamped(self):
        from tools.cost_optimizer import cost_optimizer
        output = cost_optimizer(model="gpt-4o", input_tokens="abc", output_tokens=None)
        data = json.loads(output)
        assert data["success"] is True
        assert data["analysis"]["costs"]["total_cost"] == 0


class TestUsagePricingIntegration:
    """Pricing must come from agent.usage_pricing, not the tiny fallback table."""

    def test_claude_opus_4_6_without_provider_resolves_via_usage_pricing(self):
        from tools.cost_optimizer import cost_optimizer
        data = json.loads(cost_optimizer(
            model="claude-opus-4-6", input_tokens=1_000_000, output_tokens=1_000_000,
        ))
        assert data["success"] is True
        assert data["analysis"]["provider"] == "anthropic"
        assert data["analysis"]["pricing_source"] == "official_docs_snapshot"
        # $5/MTok input + $25/MTok output from the official Anthropic snapshot.
        assert data["analysis"]["costs"]["total_cost"] == 30.0

    def test_explicit_provider_resolves_same_model(self):
        from tools.cost_optimizer import cost_optimizer
        data = json.loads(cost_optimizer(model="claude-opus-4-6", provider="anthropic"))
        assert data["success"] is True
        assert data["analysis"]["provider"] == "anthropic"

    def test_get_pricing_entry_is_actually_consulted(self, monkeypatch):
        import agent.usage_pricing as up
        calls = []
        original = up.get_pricing_entry

        def spy(model, *args, **kwargs):
            calls.append((model, kwargs.get("provider")))
            return original(model, *args, **kwargs)

        monkeypatch.setattr(up, "get_pricing_entry", spy)
        from tools.cost_optimizer import cost_optimizer
        data = json.loads(cost_optimizer(model="claude-opus-4-6"))
        assert data["success"] is True
        assert ("claude-opus-4-6", "anthropic") in calls

    def test_openrouter_route_id_uses_usage_pricing(self, monkeypatch):
        from decimal import Decimal
        import agent.usage_pricing as up
        calls = []

        def fake_get_pricing_entry(model, provider=None, *args, **kwargs):
            calls.append((model, provider))
            if provider == "openrouter" and model == "claude-sonnet-4.6":
                return up.PricingEntry(
                    input_cost_per_million=Decimal(3),
                    output_cost_per_million=Decimal(15),
                    source="provider_models_api",
                    pricing_version="openrouter-models-api",
                )
            return None

        monkeypatch.setattr(up, "get_pricing_entry", fake_get_pricing_entry)
        from tools.cost_optimizer import cost_optimizer
        data = json.loads(cost_optimizer(model="openrouter/claude-sonnet-4.6"))
        assert data["success"] is True
        assert data["analysis"]["provider"] == "openrouter"
        assert data["analysis"]["pricing_source"] == "provider_models_api"
        assert ("claude-sonnet-4.6", "openrouter") in calls

    def test_comparison_derived_from_full_catalog(self):
        from tools.cost_optimizer import cost_optimizer
        data = json.loads(cost_optimizer(provider="anthropic"))
        assert data["success"] is True
        models = {entry["model"] for entry in data["comparison"]}
        assert "claude-opus-4-6" in models
        assert len(models) > 8  # far more than the old 8-entry fallback table
        assert all(entry["provider"] == "anthropic" for entry in data["comparison"])

    def test_alternatives_derived_from_full_catalog(self):
        from tools.cost_optimizer import cost_optimizer
        data = json.loads(cost_optimizer(model="claude-opus-4-6"))
        assert data["success"] is True
        alt_models = {entry["model"] for entry in data["alternatives"]}
        assert alt_models - {"claude-sonnet-4-6", "claude-haiku-4-5", "gpt-4o", "gpt-4o-mini"}

    def test_catalog_miss_does_not_fall_back_when_pricing_importable(self, monkeypatch):
        import agent.usage_pricing as up
        monkeypatch.setattr(up, "get_pricing_entry", lambda *a, **k: None)
        from tools.cost_optimizer import cost_optimizer
        # gpt-4o IS in the fallback table: a catalog miss must still be Unknown, not fallback.
        data = json.loads(cost_optimizer(model="gpt-4o"))
        assert data["success"] is False
        assert "Unknown model" in data["error"]

    def test_fallback_used_only_on_genuine_import_failure(self, monkeypatch):
        import sys
        monkeypatch.setitem(sys.modules, "agent.usage_pricing", None)
        from tools.cost_optimizer import cost_optimizer
        data = json.loads(cost_optimizer(model="gpt-4o"))
        assert data["success"] is True
        assert data["analysis"]["provider"] == "openai"
        assert data["analysis"]["pricing_source"] == "fallback"


class TestCostOptimizerSchema:
    def test_schema_has_required_fields(self):
        from tools.cost_optimizer import COST_OPTIMIZER_SCHEMA
        assert COST_OPTIMIZER_SCHEMA["name"] == "cost_optimizer"
        props = COST_OPTIMIZER_SCHEMA["parameters"]["properties"]
        assert "model" in props
        assert "input_tokens" in props
        assert "output_tokens" in props
        assert "task_id" in props


class TestCostTierPricingAndDiscovery:
    def test_gemini_pro_whole_request_tier_boundary(self):
        """Gemini Pro charges *_above rates on the whole request above 200k prompt tokens."""
        from tools.cost_optimizer import cost_optimizer

        at_threshold = json.loads(cost_optimizer(
            model="gemini-2.5-pro", input_tokens=200_000, output_tokens=1_000,
        ))
        above_threshold = json.loads(cost_optimizer(
            model="gemini-2.5-pro", input_tokens=200_001, output_tokens=1_000,
        ))
        assert at_threshold["success"] is True and above_threshold["success"] is True
        assert at_threshold["analysis"]["costs"]["input_cost"] == 0.25
        assert at_threshold["analysis"]["costs"]["output_cost"] == 0.01
        # Above the threshold the whole request uses $2.50/MTok input and $15/MTok output.
        assert above_threshold["analysis"]["costs"]["input_cost"] == 0.500003
        assert above_threshold["analysis"]["costs"]["output_cost"] == 0.015
        assert above_threshold["analysis"]["costs"]["total_cost"] == 0.515003

    def test_comparison_uses_tier_aware_estimator(self):
        from tools.cost_optimizer import cost_optimizer

        data = json.loads(cost_optimizer(provider="google", input_tokens=300_000, output_tokens=1_000))
        assert data["success"] is True
        by_model = {row["model"]: row for row in data["comparison"]}
        expected = (300_000 * 2.50 + 1_000 * 15.00) / 1_000_000
        assert by_model["gemini-2.5-pro"]["total_cost"] == round(expected, 6)

    def test_alternatives_use_tier_aware_estimator(self, monkeypatch):
        """Alternatives for a costly route must bill a >200k-token Gemini Pro alternative at tier rates."""
        import tools.cost_optimizer as co

        monkeypatch.setattr(co, "known_models", lambda: [
            {"model": "gemini-3.1-pro", "provider": "google", "input": 2.0, "output": 12.0},
            {"model": "gemini-2.5-pro", "provider": "google", "input": 1.25, "output": 10.0},
        ])
        data = json.loads(co.cost_optimizer(
            model="gemini-3.1-pro", provider="google", input_tokens=300_000, output_tokens=0,
        ))
        assert data["success"] is True
        alt = {row["model"]: row for row in data["alternatives"]}
        assert "gemini-2.5-pro" in alt
        # 300k * $2.50/MTok whole-request tier above 200k, not base $1.25/MTok ($0.375).
        assert alt["gemini-2.5-pro"]["total_cost"] == 0.75

    def test_explicit_provider_preserves_vendor_qualified_model_id(self, monkeypatch):
        from decimal import Decimal
        import agent.usage_pricing as up

        calls = []

        def fake_get_pricing_entry(model, provider=None, *args, **kwargs):
            calls.append((model, provider))
            if provider == "openrouter" and model == "anthropic/claude-sonnet-4.6":
                return up.PricingEntry(
                    input_cost_per_million=Decimal(3),
                    output_cost_per_million=Decimal(15),
                    source="provider_models_api",
                    pricing_version="openrouter-models-api",
                )
            return None

        monkeypatch.setattr(up, "get_pricing_entry", fake_get_pricing_entry)
        from tools.cost_optimizer import cost_optimizer
        data = json.loads(cost_optimizer(
            model="anthropic/claude-sonnet-4.6", provider="openrouter",
            input_tokens=1_000, output_tokens=500,
        ))
        assert data["success"] is True
        assert data["analysis"]["provider"] == "openrouter"
        assert ("anthropic/claude-sonnet-4.6", "openrouter") in calls
        assert data["analysis"]["costs"]["total_cost"] == 0.0105

    def test_discovered_via_normal_registry_and_opt_in_toolset(self):
        from tools.registry import discover_builtin_tools, registry
        from tools.toolsets import (
            CONFIGURABLE_TOOLSETS,
            _DEFAULT_OFF_TOOLSETS,
            _get_platform_tools,
            resolve_toolset,
        )

        assert any(key == "cost" for key, _label, _desc in CONFIGURABLE_TOOLSETS)
        assert "cost" in _DEFAULT_OFF_TOOLSETS
        discover_builtin_tools()
        entry = registry.get_entry("cost_optimizer")
        assert entry is not None and entry.toolset == "cost"
        result = json.loads(registry.dispatch("cost_optimizer", {"model": "gpt-4o"}))
        assert result["success"] is True
        assert set(resolve_toolset("cost")) == {"cost_optimizer", "model_recommend"}
        assert "cost" not in _get_platform_tools({}, "cli")
        assert "cost" in _get_platform_tools({"platform_toolsets": {"cli": ["cost"]}}, "cli")
