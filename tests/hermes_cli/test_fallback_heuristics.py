"""Unit tests for fallback heuristics and criteria resolution (hermes_cli/fallback_heuristics.py)."""

from __future__ import annotations

import json
import types
import unittest
from unittest.mock import patch

from hermes_cli.fallback_config import get_fallback_chain
from hermes_cli.fallback_heuristics import (
    FallbackCriteria,
    ModelCandidateMetadata,
    clear_candidate_cache,
    discover_existing_providers,
    enrich_model_metadata,
    extract_context_window_from_name,
    extract_date_snapshot,
    extract_param_size_b,
    extract_vendor,
    extract_version_tuple,
    filter_and_rank_candidates,
    get_candidate_models,
    is_flash_model,
    is_free_model_slug,
    normalize_provider_name,
    parse_fallback_criteria,
    parse_provider_list,
    resolve_fallback_candidates,
    resolve_fallback_entry,
    select_top_candidates,
)


def _sample_free_candidates(provider: str = "nous") -> list[ModelCandidateMetadata]:
    return [
        ModelCandidateMetadata(
            id="nvidia/nemotron-3-super-120b-a12b:free",
            provider=provider,
            is_free=True,
            param_size_b=120.0,
            context_window=65536,
            supports_tools=True,
            is_flash=False,
            vendor="nvidia",
        ),
        ModelCandidateMetadata(
            id="meta-llama/llama-3.3-70b-instruct:free",
            provider=provider,
            is_free=True,
            param_size_b=70.0,
            context_window=131072,
            supports_tools=True,
            is_flash=False,
            vendor="meta-llama",
        ),
        ModelCandidateMetadata(
            id="google/gemini-2.0-flash-exp:free",
            provider=provider,
            is_free=True,
            param_size_b=3.0,
            context_window=1048576,
            supports_tools=True,
            is_flash=True,
            vendor="google",
            version_tuple=(2, 0),
        ),
    ]


class TestParseFallbackCriteria(unittest.TestCase):
    def test_shorthand_strings(self):
        c1 = parse_fallback_criteria("largest_parameter_count_free")
        self.assertEqual(c1.sort_by, "largest_parameter_count")
        self.assertTrue(c1.free_only)
        self.assertTrue(c1.require_tools)

        c1_alias = parse_fallback_criteria("largest_free")
        self.assertEqual(c1_alias.sort_by, "largest_parameter_count")

        c2 = parse_fallback_criteria("greatest_context_free")
        self.assertEqual(c2.sort_by, "greatest_context")
        self.assertTrue(c2.free_only)

        c3 = parse_fallback_criteria("smallest_free")
        self.assertEqual(c3.sort_by, "smallest")
        self.assertTrue(c3.free_only)

        c4 = parse_fallback_criteria("latest_flash_free")
        self.assertEqual(c4.sort_by, "latest_flash")
        self.assertTrue(c4.flash_only)
        self.assertTrue(c4.free_only)

        c5 = parse_fallback_criteria("latest")
        self.assertEqual(c5.sort_by, "latest")

        c6 = parse_fallback_criteria("cheapest")
        self.assertEqual(c6.sort_by, "cheapest")

        c7 = parse_fallback_criteria("paid_fallback")
        self.assertTrue(c7.paid_only)
        self.assertTrue(c7.exclude_primary_provider)
        self.assertTrue(c7.one_per_provider)

    def test_auto_and_heuristic_prefixes(self):
        c1 = parse_fallback_criteria("auto:free:largest_parameter_count")
        self.assertEqual(c1.sort_by, "largest_parameter_count")
        self.assertTrue(c1.free_only)

        c1_alias = parse_fallback_criteria("auto:free:largest")
        self.assertEqual(c1_alias.sort_by, "largest_parameter_count")

        c2 = parse_fallback_criteria("heuristic:greatest_context")
        self.assertEqual(c2.sort_by, "greatest_context")

    def test_dict_criteria_and_human_readable_specs(self):
        data = {
            "criteria": {
                "providers": ["anthropic", "openai-codex", "openrouter"],
                "exclude_providers": ["anthropic"],
                "exclude_models": ["*preview*"],
                "sort_by": "cheapest",
                "paid_only": True,
                "max_cost": "$5/m",
                "require_tools": True,
                "flash": False,
                "vendor": "google",
                "filter": "flash-exp",
                "min_context": "128k",
                "max_context": "1m",
                "min_params": "30b",
                "max_params": "120b",
                "one_per_provider": True,
                "exclude_primary_provider": True,
                "max_candidates": 5,
            }
        }
        c = parse_fallback_criteria(data)
        self.assertEqual(c.providers, ("anthropic", "openai-codex", "openrouter"))
        self.assertEqual(c.exclude_providers, ("anthropic",))
        self.assertEqual(c.exclude_models, ("*preview*",))
        self.assertEqual(c.sort_by, "cheapest")
        self.assertTrue(c.paid_only)
        self.assertEqual(c.max_cost, 5.0)
        self.assertTrue(c.require_tools)
        self.assertEqual(c.vendor, "google")
        self.assertEqual(c.name_filter, "flash-exp")
        self.assertEqual(c.min_context, 131072)
        self.assertEqual(c.max_context, 1000000)
        self.assertEqual(c.min_params, 30.0)
        self.assertEqual(c.max_params, 120.0)
        self.assertTrue(c.one_per_provider)
        self.assertTrue(c.exclude_primary_provider)
        self.assertEqual(c.max_candidates, 5)

    def test_describe(self):
        c = FallbackCriteria(
            sort_by="cheapest",
            paid_only=True,
            max_cost=5.0,
            one_per_provider=True,
            exclude_primary_provider=True,
        )
        desc = c.describe()
        self.assertIn("paid_only", desc)
        self.assertIn("cheapest", desc)
        self.assertIn("$5/M", desc)
        self.assertIn("one_per_provider", desc)
        self.assertIn("exclude_primary_provider", desc)


class TestHeuristicExtractors(unittest.TestCase):
    def test_extract_param_size_b(self):
        self.assertEqual(extract_param_size_b("meta-llama/llama-3.3-70b-instruct"), 70.0)
        self.assertEqual(extract_param_size_b("openai/gpt-405b"), 405.0)
        self.assertEqual(extract_param_size_b("qwen/qwen-2.5-0.5b"), 0.5)
        self.assertEqual(extract_param_size_b("google/gemini-1.5b"), 1.5)
        self.assertEqual(extract_param_size_b("qwen/qwen-2.5-coder-32b-instruct:free"), 32.0)
        self.assertEqual(extract_param_size_b("mistralai/mixtral-8x7b-instruct"), 56.0)
        self.assertEqual(extract_param_size_b("mistralai/mixtral-8x22b-instruct"), 176.0)
        self.assertEqual(extract_param_size_b("nvidia/nemotron-3-super-120b-a12b:free"), 120.0)
        self.assertEqual(extract_param_size_b("thinkingmachines/inkling-small:free"), 7.0)
        self.assertEqual(extract_param_size_b("poolside/laguna-xs-2.1:free"), 1.0)
        self.assertEqual(extract_param_size_b("anthropic/claude-opus-5"), 100.0)

    def test_word_boundary_qualitative_tiers(self):
        self.assertEqual(extract_param_size_b("galaxy-axis-70b"), 70.0)
        self.assertEqual(extract_param_size_b("prompt-model-mini"), 3.0)

    def test_extract_context_window(self):
        self.assertEqual(extract_context_window_from_name("llama-3-70b-128k"), 131072)
        self.assertEqual(extract_context_window_from_name("model-32k"), 32768)
        self.assertEqual(extract_context_window_from_name("model-200k"), 200000)
        self.assertEqual(extract_context_window_from_name("gemini-1m"), 1000000)
        self.assertEqual(extract_context_window_from_name("gemini-2m"), 2000000)
        self.assertEqual(extract_context_window_from_name("unknown-model", default=8192), 8192)

    def test_is_flash_model(self):
        self.assertTrue(is_flash_model("google/gemini-2.0-flash-exp:free"))
        self.assertTrue(is_flash_model("deepseek/deepseek-v4.1-flash"))
        self.assertTrue(is_flash_model("qwen/qwen3.8-flash"))
        self.assertFalse(is_flash_model("anthropic/claude-opus-5"))
        self.assertFalse(is_flash_model("meta-llama/llama-3.3-70b-instruct:free"))

    def test_is_free_model_slug(self):
        self.assertTrue(is_free_model_slug("meta-llama/llama-3.3-70b-instruct:free"))
        self.assertTrue(is_free_model_slug("stealth/union-alpha"))
        self.assertFalse(is_free_model_slug("anthropic/claude-opus-5"))

    def test_extract_vendor(self):
        self.assertEqual(extract_vendor("google/gemini-2.5-flash"), "google")
        self.assertEqual(extract_vendor("meta-llama/llama-3.3-70b"), "meta-llama")
        self.assertEqual(extract_vendor("qwen/qwen-2.5-coder"), "qwen")
        self.assertEqual(extract_vendor("bare-model"), "")

    def test_extract_version_tuple(self):
        self.assertEqual(extract_version_tuple("gemini-3.8-flash"), (3, 8))
        self.assertEqual(extract_version_tuple("llama-3.3-70b"), (3, 3))
        self.assertEqual(extract_version_tuple("llama-3.1-70b"), (3, 1))
        self.assertEqual(extract_version_tuple("v4.1"), (4, 1))

    def test_extract_date_snapshot(self):
        self.assertEqual(extract_date_snapshot("deepseek-v4-flash-0731"), 20240731.0)
        self.assertEqual(extract_date_snapshot("model-20241022"), 20241022.0)

    def test_provider_normalization_and_list_parsing(self):
        self.assertEqual(normalize_provider_name("or"), "openrouter")
        self.assertEqual(normalize_provider_name("nous-portal"), "nous")
        self.assertEqual(normalize_provider_name("auto"), "auto")
        self.assertEqual(parse_provider_list("or, nous-portal; anthropic"), ("openrouter", "nous", "anthropic"))


class TestFilterAndRankCandidates(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            ModelCandidateMetadata(
                id="qwen/qwen-2.5-coder-32b-instruct:free",
                provider="openrouter",
                is_free=True,
                param_size_b=32.0,
                context_window=32768,
                supports_tools=True,
                is_flash=False,
                vendor="qwen",
                input_cost_per_m=0.0,
                output_cost_per_m=0.0,
            ),
            ModelCandidateMetadata(
                id="meta-llama/llama-3.3-70b-instruct:free",
                provider="openrouter",
                is_free=True,
                param_size_b=70.0,
                context_window=131072,
                supports_tools=True,
                is_flash=False,
                vendor="meta-llama",
                input_cost_per_m=0.0,
                output_cost_per_m=0.0,
            ),
            ModelCandidateMetadata(
                id="nvidia/nemotron-3-super-120b-a12b:free",
                provider="nous",
                is_free=True,
                param_size_b=120.0,
                context_window=65536,
                supports_tools=True,
                is_flash=False,
                vendor="nvidia",
                input_cost_per_m=0.0,
                output_cost_per_m=0.0,
            ),
            ModelCandidateMetadata(
                id="google/gemini-2.0-flash-exp:free",
                provider="openrouter",
                is_free=True,
                param_size_b=3.0,
                context_window=1048576,
                supports_tools=True,
                is_flash=True,
                vendor="google",
                version_tuple=(2, 0),
                input_cost_per_m=0.0,
                output_cost_per_m=0.0,
            ),
            ModelCandidateMetadata(
                id="google/gemini-1.5-flash:free",
                provider="openrouter",
                is_free=True,
                param_size_b=3.0,
                context_window=1048576,
                supports_tools=True,
                is_flash=True,
                vendor="google",
                version_tuple=(1, 5),
                input_cost_per_m=0.0,
                output_cost_per_m=0.0,
            ),
            ModelCandidateMetadata(
                id="paid-large-model/405b",
                provider="anthropic",
                is_free=False,
                param_size_b=405.0,
                context_window=200000,
                supports_tools=True,
                vendor="paid",
                input_cost_per_m=15.0,
                output_cost_per_m=75.0,
            ),
            ModelCandidateMetadata(
                id="paid-budget-model/70b",
                provider="openai-codex",
                is_free=False,
                param_size_b=70.0,
                context_window=128000,
                supports_tools=True,
                vendor="openai",
                input_cost_per_m=1.0,
                output_cost_per_m=4.0,
            ),
            ModelCandidateMetadata(
                id="paid-mid-model/100b",
                provider="openrouter",
                is_free=False,
                param_size_b=100.0,
                context_window=200000,
                supports_tools=True,
                vendor="anthropic",
                input_cost_per_m=3.0,
                output_cost_per_m=15.0,
            ),
            ModelCandidateMetadata(
                id="no-tools-model:free",
                provider="openrouter",
                is_free=True,
                param_size_b=70.0,
                context_window=32768,
                supports_tools=False,
            ),
        ]

    def test_filter_free_and_tools(self):
        criteria = FallbackCriteria(sort_by="largest_parameter_count", free_only=True, require_tools=True)
        ranked = filter_and_rank_candidates(self.candidates, criteria)
        ids = [c.id for c in ranked]
        self.assertNotIn("paid-large-model/405b", ids)
        self.assertNotIn("no-tools-model:free", ids)

    def test_rank_largest_parameter_count(self):
        criteria = FallbackCriteria(sort_by="largest_parameter_count", free_only=True, require_tools=True)
        ranked = filter_and_rank_candidates(self.candidates, criteria)
        self.assertEqual(ranked[0].id, "nvidia/nemotron-3-super-120b-a12b:free")
        self.assertEqual(ranked[1].id, "meta-llama/llama-3.3-70b-instruct:free")
        self.assertEqual(ranked[2].id, "qwen/qwen-2.5-coder-32b-instruct:free")

    def test_rank_greatest_context(self):
        criteria = FallbackCriteria(sort_by="greatest_context", free_only=True, require_tools=True)
        ranked = filter_and_rank_candidates(self.candidates, criteria)
        self.assertIn("gemini", ranked[0].id)
        self.assertEqual(ranked[0].context_window, 1048576)
        self.assertEqual(ranked[2].id, "meta-llama/llama-3.3-70b-instruct:free")

    def test_rank_smallest(self):
        criteria = FallbackCriteria(sort_by="smallest", free_only=True, require_tools=True)
        ranked = filter_and_rank_candidates(self.candidates, criteria)
        self.assertIn("gemini", ranked[0].id)
        self.assertEqual(ranked[-1].id, "nvidia/nemotron-3-super-120b-a12b:free")

    def test_rank_latest_flash(self):
        criteria = FallbackCriteria(sort_by="latest_flash", flash_only=True, free_only=True)
        ranked = filter_and_rank_candidates(self.candidates, criteria)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0].id, "google/gemini-2.0-flash-exp:free")
        self.assertEqual(ranked[1].id, "google/gemini-1.5-flash:free")

    def test_filter_vendor(self):
        criteria = FallbackCriteria(vendor="google", free_only=True)
        ranked = filter_and_rank_candidates(self.candidates, criteria)
        self.assertTrue(all("google" in c.id for c in ranked))

    def test_paid_only_max_cost_and_cheapest(self):
        # blended cost: budget = (3*1 + 4)/4 = 1.75; mid = (3*3 + 15)/4 = 6.0; large = (3*15 + 75)/4 = 30.0
        criteria = FallbackCriteria(
            sort_by="cheapest",
            paid_only=True,
            max_cost=10.0,
            require_tools=True,
        )
        ranked = filter_and_rank_candidates(self.candidates, criteria)
        self.assertEqual([c.id for c in ranked], ["paid-budget-model/70b", "paid-mid-model/100b"])
        self.assertAlmostEqual(ranked[0].blended_cost_per_m or 0.0, 1.75)
        self.assertAlmostEqual(ranked[1].blended_cost_per_m or 0.0, 6.0)

    def test_min_and_max_params_filters(self):
        criteria = FallbackCriteria(
            sort_by="largest_parameter_count",
            free_only=False,
            min_params=50.0,
            max_params=150.0,
            require_tools=True,
        )
        ranked = filter_and_rank_candidates(self.candidates, criteria)
        self.assertTrue(len(ranked) >= 3)
        for c in ranked:
            self.assertIsNotNone(c.param_size_b)
            self.assertGreaterEqual(c.param_size_b, 50.0)
            self.assertLessEqual(c.param_size_b, 150.0)

    def test_exclude_primary_provider_and_exclude_models(self):
        criteria = FallbackCriteria(
            sort_by="largest_parameter_count",
            paid_only=True,
            current_provider="anthropic",
            exclude_primary_provider=True,
            exclude_models=("*mid*",),
            require_tools=True,
        )
        ranked = filter_and_rank_candidates(self.candidates, criteria)
        self.assertEqual([c.id for c in ranked], ["paid-budget-model/70b"])

    def test_provider_preference_and_one_per_provider(self):
        cands = [
            ModelCandidateMetadata(id="a/big", provider="openrouter", param_size_b=120.0, supports_tools=True),
            ModelCandidateMetadata(id="a/second", provider="openrouter", param_size_b=70.0, supports_tools=True),
            ModelCandidateMetadata(id="b/top", provider="anthropic", param_size_b=90.0, supports_tools=True),
            ModelCandidateMetadata(id="c/top", provider="openai-codex", param_size_b=80.0, supports_tools=True),
        ]
        criteria = FallbackCriteria(
            providers=("anthropic", "openai-codex", "openrouter"),
            free_only=False,
            sort_by="provider_preference",
            one_per_provider=True,
            max_candidates=3,
        )
        ranked = filter_and_rank_candidates(cands, criteria)
        selected = select_top_candidates(ranked, criteria, 3)
        self.assertEqual([c.provider for c in selected], ["anthropic", "openai-codex", "openrouter"])
        self.assertEqual([c.id for c in selected], ["b/top", "c/top", "a/big"])


class TestMetadataPricingExtraction(unittest.TestCase):
    def test_openrouter_pricing_conversion_and_negative_sentinel_ignored(self):
        raw_paid = {
            "context_length": 200000,
            "pricing": {"prompt": "0.000003", "completion": "0.000015"},
            "supported_parameters": ["tools"],
        }
        with patch("agent.model_metadata.fetch_model_metadata", return_value={}), \
             patch("agent.models_dev.get_model_info", return_value=None):
            meta = enrich_model_metadata("anthropic/claude-sonnet-4", provider="openrouter", raw_item=raw_paid)
        self.assertFalse(meta.is_free)
        self.assertAlmostEqual(meta.input_cost_per_m or 0.0, 3.0)
        self.assertAlmostEqual(meta.output_cost_per_m or 0.0, 15.0)
        self.assertTrue(meta.supports_tools)

        raw_sentinel = {
            "context_length": 128000,
            "pricing": {"prompt": "-1", "completion": "-1"},
        }
        with patch("agent.model_metadata.fetch_model_metadata", return_value={}), \
             patch("agent.models_dev.get_model_info", return_value=None):
            meta_s = enrich_model_metadata("openrouter/auto", provider="openrouter", raw_item=raw_sentinel)
        self.assertFalse(meta_s.is_free)
        self.assertIsNone(meta_s.input_cost_per_m)
        self.assertIsNone(meta_s.output_cost_per_m)

    def test_models_dev_pricing_extraction(self):
        models_dev_info = types.SimpleNamespace(
            name="GPT-5",
            context_window=128000,
            release_date="2026-03-01",
            tool_call=True,
            cost_input=2.0,
            cost_output=8.0,
            has_cost_data=lambda: True,
        )
        with patch("agent.model_metadata.fetch_model_metadata", return_value={}), \
             patch("agent.models_dev.get_model_info", return_value=models_dev_info):
            meta = enrich_model_metadata("openai/gpt-5", provider="openai")
        self.assertFalse(meta.is_free)
        self.assertEqual(meta.context_window, 128000)
        self.assertTrue(meta.supports_tools)
        self.assertAlmostEqual(meta.input_cost_per_m or 0.0, 2.0)
        self.assertAlmostEqual(meta.output_cost_per_m or 0.0, 8.0)


class TestResolveFallbackEntry(unittest.TestCase):
    def setUp(self):
        clear_candidate_cache()

    def tearDown(self):
        clear_candidate_cache()

    def test_static_entry_preserved(self):
        entry = {"provider": "anthropic", "model": "claude-sonnet-5"}
        res = resolve_fallback_entry(entry)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["model"], "claude-sonnet-5")

    def test_heuristic_entry_resolves_candidates(self):
        cands = _sample_free_candidates("openrouter")
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=cands):
            entry = {"provider": "openrouter", "heuristic": "largest_parameter_count_free"}
            res = resolve_fallback_entry(entry, max_candidates=3)
        self.assertEqual(len(res), 3)
        self.assertEqual(res[0]["provider"], "openrouter")
        self.assertEqual(res[0]["model"], "nvidia/nemotron-3-super-120b-a12b:free")
        self.assertEqual(res[0]["criteria_rank"], 1)

    def test_fallback_chain_integration(self):
        cands = _sample_free_candidates("openrouter")
        config = {
            "fallback_heuristics": True,
            "fallback_providers": [
                {"provider": "openrouter", "heuristic": "largest_parameter_count_free", "max_candidates": 2},
                {"provider": "anthropic", "model": "claude-sonnet-5"},
            ],
        }
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=cands):
            chain = get_fallback_chain(config)
        self.assertEqual(len(chain), 3)
        self.assertEqual(chain[-1]["model"], "claude-sonnet-5")
        self.assertEqual(chain[0]["provider"], "openrouter")

    def test_fallback_heuristics_off_by_default(self):
        config = {
            "fallback_providers": [
                {"heuristic": "largest_parameter_count_free"},
                {"provider": "anthropic", "model": "claude-sonnet-5"},
            ]
        }
        chain = get_fallback_chain(config)
        self.assertEqual(len(chain), 1)
        self.assertEqual(chain[0]["model"], "claude-sonnet-5")

    def test_candidate_cache_and_clear(self):
        sample = {"cand-1": ModelCandidateMetadata(id="cand-1", provider="openrouter")}
        with patch("hermes_cli.fallback_heuristics._gather_openrouter_candidates", return_value=sample) as mock_gather:
            cands1 = get_candidate_models("openrouter")
            cands2 = get_candidate_models("openrouter")
            self.assertEqual(mock_gather.call_count, 1)
            self.assertEqual([c.id for c in cands1], [c.id for c in cands2])
            clear_candidate_cache()
            cands3 = get_candidate_models("openrouter")
            self.assertEqual(mock_gather.call_count, 2)
            self.assertEqual([c.id for c in cands3], ["cand-1"])

    def test_agent_init_fallback_entries(self):
        from agent.agent_init_fallback import _fallback_entries

        cands = _sample_free_candidates("openrouter")
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=cands):
            entries = _fallback_entries([
                {
                    "provider": "openrouter",
                    "heuristic": "greatest_context_free",
                    "max_candidates": 2,
                    "heuristic_enabled": True,
                },
                {"provider": "anthropic", "model": "claude-sonnet-5"},
            ])
        self.assertIsInstance(entries, list)
        self.assertEqual(len(entries), 3)
        self.assertEqual(entries[0]["provider"], "openrouter")
        self.assertEqual(entries[-1]["model"], "claude-sonnet-5")

    def test_default_provider_is_nous(self):
        c = FallbackCriteria()
        self.assertEqual(c.provider, "nous")
        self.assertEqual(c.model_provider, "nous")

    def test_model_provider_alias_and_setter(self):
        c = FallbackCriteria()
        c.model_provider = "openrouter"
        self.assertEqual(c.provider, "openrouter")
        self.assertEqual(c.model_provider, "openrouter")

    def test_parse_model_provider_in_dict(self):
        c1 = parse_fallback_criteria({"model_provider": "openrouter", "heuristic": "greatest_context"})
        self.assertEqual(c1.provider, "openrouter")

        c2 = parse_fallback_criteria({"criteria": {"model_provider": "openrouter", "sort_by": "latest"}})
        self.assertEqual(c2.provider, "openrouter")

        c3 = parse_fallback_criteria("model_provider:openrouter, largest_parameter_count")
        self.assertEqual(c3.provider, "openrouter")

        c4 = parse_fallback_criteria("provider=openrouter, greatest_context")
        self.assertEqual(c4.provider, "openrouter")

        c5 = parse_fallback_criteria("nous:latest_flash_free")
        self.assertEqual(c5.provider, "nous")
        self.assertTrue(c5.flash_only)

    def test_resolve_fallback_entry_defaults_to_nous(self):
        cands = _sample_free_candidates("nous")
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=cands):
            entry = {"heuristic": "largest_parameter_count_free"}
            res = resolve_fallback_entry(entry, max_candidates=2)
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0]["provider"], "nous")
        self.assertIn("largest parameter count", res[0]["criteria_matched"])

    def test_resolve_fallback_entry_with_model_provider(self):
        cands = _sample_free_candidates("openrouter")
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=cands):
            entry = {"model_provider": "openrouter", "heuristic": "largest_parameter_count_free"}
            res = resolve_fallback_entry(entry, max_candidates=2)
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0]["provider"], "openrouter")

    def test_multi_provider_paid_failover_and_route_exact_exclusion(self):
        by_provider = {
            "anthropic": [
                ModelCandidateMetadata(
                    id="claude-sonnet-4.6", provider="anthropic", is_free=False,
                    param_size_b=100.0, supports_tools=True, input_cost_per_m=3.0, output_cost_per_m=15.0,
                ),
            ],
            "openrouter": [
                ModelCandidateMetadata(
                    id="claude-sonnet-4.6", provider="openrouter", is_free=False,
                    param_size_b=100.0, supports_tools=True, input_cost_per_m=3.0, output_cost_per_m=15.0,
                ),
                ModelCandidateMetadata(
                    id="openai/gpt-5", provider="openrouter", is_free=False,
                    param_size_b=90.0, supports_tools=True, input_cost_per_m=2.0, output_cost_per_m=8.0,
                ),
            ],
            "openai-codex": [
                ModelCandidateMetadata(
                    id="gpt-5-codex", provider="openai-codex", is_free=False,
                    param_size_b=95.0, supports_tools=True, input_cost_per_m=2.5, output_cost_per_m=10.0,
                ),
            ],
        }

        def fake_get(provider="nous", **kwargs):
            return list(by_provider.get(provider, []))

        with patch("hermes_cli.fallback_heuristics.get_candidate_models", side_effect=fake_get):
            entry = {
                "criteria": {
                    "providers": ["anthropic", "openai-codex", "openrouter"],
                    "paid_only": True,
                    "one_per_provider": True,
                    "sort_by": "largest_parameter_count",
                    "max_candidates": 3,
                },
                "_exclude_routes": [("anthropic", "claude-sonnet-4.6")],
            }
            res = resolve_fallback_entry(entry)
        # anthropic/claude-sonnet-4.6 is excluded, but openrouter/claude-sonnet-4.6 stays eligible!
        self.assertEqual(
            [(r["provider"], r["model"]) for r in res],
            [("openrouter", "claude-sonnet-4.6"), ("openai-codex", "gpt-5-codex")],
        )

    def test_discover_existing_providers_auto_resolution(self):
        cfg = {"model": {"provider": "anthropic", "default": "claude-opus-4.6"}}
        with patch("hermes_cli.fallback_heuristics._discover_from_switch_providers", side_effect=lambda add: (add("openai-codex"), add("openrouter"))), \
             patch("hermes_cli.fallback_heuristics._discover_from_auth_status"):
            discovered = discover_existing_providers(config=cfg)
        self.assertIn("anthropic", discovered)
        self.assertIn("openai-codex", discovered)
        self.assertIn("openrouter", discovered)

        cands_by_prov = {
            "openai-codex": [ModelCandidateMetadata(id="gpt-5", provider="openai-codex", is_free=False, param_size_b=90.0, supports_tools=True)],
            "openrouter": [ModelCandidateMetadata(id="deepseek/deepseek-v4", provider="openrouter", is_free=False, param_size_b=120.0, supports_tools=True)],
        }
        with patch("hermes_cli.fallback_heuristics.discover_existing_providers", return_value=["anthropic", "openai-codex", "openrouter"]), \
             patch("hermes_cli.fallback_heuristics.get_candidate_models", side_effect=lambda provider="nous", **kw: list(cands_by_prov.get(provider, []))):
            entry = {
                "criteria": {
                    "providers": "auto",
                    "paid_only": True,
                    "exclude_primary_provider": True,
                    "current_provider": "anthropic",
                    "one_per_provider": True,
                }
            }
            resolved = resolve_fallback_entry(entry, config=cfg)
            ids = resolve_fallback_candidates("auto", entry["criteria"], config=cfg)
        self.assertEqual([r["provider"] for r in resolved], ["openrouter", "openai-codex"])
        self.assertEqual(ids, ["deepseek/deepseek-v4", "gpt-5"])

    def test_fallback_criteria_reasoning_effort(self):
        c = FallbackCriteria()
        self.assertIsNone(c.reasoning_effort)

        c1 = parse_fallback_criteria({"reasoning_effort": "low", "heuristic": "latest_flash"})
        self.assertEqual(c1.reasoning_effort, "low")
        self.assertIn("reasoning:low", c1.describe())

        c2 = parse_fallback_criteria("thinking:none, largest_parameter_count_free")
        self.assertEqual(c2.reasoning_effort, "none")
        self.assertIn("reasoning:none", c2.describe())

        c3 = parse_fallback_criteria("reasoning:default, greatest_context")
        self.assertEqual(c3.reasoning_effort, "default")
        self.assertNotIn("reasoning:default", c3.describe())

    def test_reresolve_fallback_reasoning_config_precedence(self):
        from agent.chat_completion_helpers import _reresolve_fallback_reasoning_config

        agent = types.SimpleNamespace(model="stepfun/step-3.7-flash:free", reasoning_config={"enabled": True, "effort": "high"})
        with patch("hermes_cli.config.load_config", return_value={"agent": {"reasoning_effort": "high"}}):
            _reresolve_fallback_reasoning_config(agent, {"_is_heuristic": True})
            self.assertEqual(agent.reasoning_config, {"native": True})

            _reresolve_fallback_reasoning_config(agent, {"reasoning_effort": "low"})
            self.assertEqual(agent.reasoning_config, {"enabled": True, "effort": "low"})

            _reresolve_fallback_reasoning_config(agent, {"reasoning_effort": "none"})
            self.assertEqual(agent.reasoning_config, {"enabled": False})

            _reresolve_fallback_reasoning_config(agent, {"reasoning_effort": "default"})
            self.assertEqual(agent.reasoning_config, {"native": True})

            _reresolve_fallback_reasoning_config(agent, {"criteria": {"reasoning_effort": "medium"}})
            self.assertEqual(agent.reasoning_config, {"enabled": True, "effort": "medium"})


class TestFallbackHeuristicsToggleAndCLI(unittest.TestCase):
    """Test default-off opt-in toggle and CLI subcommands (heuristics + resolve)."""

    def test_disabled_by_default(self):
        from hermes_cli.fallback_config import is_fallback_heuristics_enabled

        self.assertFalse(is_fallback_heuristics_enabled(None))
        self.assertFalse(is_fallback_heuristics_enabled({}))
        self.assertFalse(is_fallback_heuristics_enabled({"fallback_providers": []}))

    def test_enabled_via_config_flags(self):
        from hermes_cli.fallback_config import is_fallback_heuristics_enabled

        self.assertTrue(is_fallback_heuristics_enabled({"fallback_heuristics": True}))
        self.assertFalse(is_fallback_heuristics_enabled({"fallback_heuristics": False}))
        self.assertTrue(is_fallback_heuristics_enabled({"fallback_heuristics_enabled": True}))
        self.assertTrue(is_fallback_heuristics_enabled({"agent": {"fallback_heuristics": True}}))
        self.assertTrue(is_fallback_heuristics_enabled({"fallback": {"heuristics": True}}))

    def test_entry_level_override(self):
        from hermes_cli.fallback_config import is_fallback_heuristics_enabled

        self.assertTrue(is_fallback_heuristics_enabled({"fallback_heuristics": False}, entry={"heuristic_enabled": True}))
        self.assertFalse(is_fallback_heuristics_enabled({"fallback_heuristics": True}, entry={"heuristic_enabled": False}))

    def test_chain_filtering_when_disabled_vs_enabled(self):
        cands = _sample_free_candidates("nous")
        config_disabled = {
            "fallback_heuristics": False,
            "fallback_providers": [
                {"heuristic": "largest_parameter_count_free"},
                {"provider": "anthropic", "model": "claude-sonnet-5"},
            ],
        }
        chain = get_fallback_chain(config_disabled)
        self.assertEqual(len(chain), 1)
        self.assertEqual(chain[0]["provider"], "anthropic")

        config_enabled = {
            "fallback_heuristics": True,
            "fallback_providers": [
                {"heuristic": "largest_parameter_count_free", "max_candidates": 2},
                {"provider": "anthropic", "model": "claude-sonnet-5"},
            ],
        }
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=cands):
            chain_enabled = get_fallback_chain(config_enabled)
        self.assertEqual(len(chain_enabled), 3)
        self.assertEqual(chain_enabled[0]["provider"], "nous")
        self.assertEqual(chain_enabled[-1]["provider"], "anthropic")

    def test_chain_preserves_static_model_on_entry_when_heuristics_disabled(self):
        config = {
            "fallback_heuristics": False,
            "fallback_providers": [
                {
                    "provider": "openrouter",
                    "model": "qwen/qwen-2.5-72b-instruct",
                    "heuristic": "largest_parameter_count_free",
                }
            ],
        }
        chain = get_fallback_chain(config)
        self.assertEqual(len(chain), 1)
        self.assertEqual(chain[0]["provider"], "openrouter")
        self.assertEqual(chain[0]["model"], "qwen/qwen-2.5-72b-instruct")

    def test_cmd_fallback_heuristics(self):
        from hermes_cli.fallback_cmd import cmd_fallback_heuristics

        saved_config: dict = {}

        with patch("hermes_cli.config.load_config", side_effect=lambda: dict(saved_config)), \
             patch("hermes_cli.config.save_config", side_effect=lambda cfg: (saved_config.clear(), saved_config.update(cfg))):
            cmd_fallback_heuristics(types.SimpleNamespace(heuristics_action="on"))
            self.assertTrue(saved_config.get("fallback_heuristics"))
            cmd_fallback_heuristics(types.SimpleNamespace(heuristics_action="off"))
            self.assertFalse(saved_config.get("fallback_heuristics"))

    def test_cmd_fallback_resolve_json_output(self):
        import io
        from contextlib import redirect_stdout
        from hermes_cli.fallback_cmd import cmd_fallback_resolve

        cands = [
            ModelCandidateMetadata(
                id="openai/gpt-5-mini",
                provider="openrouter",
                is_free=False,
                param_size_b=30.0,
                context_window=200000,
                supports_tools=True,
                input_cost_per_m=0.4,
                output_cost_per_m=1.6,
            ),
        ]
        args = types.SimpleNamespace(
            provider="openrouter",
            providers=None,
            exclude_providers=None,
            exclude_models=None,
            sort_by="cheapest",
            min_context="128k",
            max_context=None,
            min_params=None,
            max_params=None,
            free_only=False,
            paid_only=True,
            max_cost="$2",
            one_per_provider=None,
            exclude_primary_provider=False,
            vendor=None,
            name_filter=None,
            require_tools=None,
            max_candidates=2,
            criteria=None,
            refresh=False,
            json_output=True,
        )
        buf = io.StringIO()
        with patch("hermes_cli.config.load_config", return_value={}), \
             patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=cands), \
             redirect_stdout(buf):
            cmd_fallback_resolve(args)
        payload = json.loads(buf.getvalue())
        self.assertEqual(len(payload["candidates"]), 1)
        self.assertEqual(payload["candidates"][0]["model"], "openai/gpt-5-mini")
        self.assertEqual(payload["candidates"][0]["provider"], "openrouter")


if __name__ == "__main__":
    unittest.main()
