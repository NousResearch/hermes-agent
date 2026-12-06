"""Tests verifying resolution of all review findings (F1–F11, P3, N1–N10) on PR #133676."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.fallback_reasoning import (
    reresolve_fallback_reasoning_config,
    resolve_fallback_entry_reasoning_config,
)
from hermes_cli.fallback_config import (
    _iter_fallback_entries,
    get_fallback_chain,
    get_stored_fallback_rules,
    scoped_fallback_chain,
)
from hermes_cli.fallback_heuristics import (
    ModelCandidateMetadata,
    clear_candidate_cache,
    enrich_model_metadata,
    get_candidate_models,
    resolve_fallback_entry,
)
from hermes_constants import (
    parse_reasoning_effort,
    reset_hermes_home_override,
    resolve_reasoning_config,
    set_hermes_home_override,
)


class TestReviewFindings(unittest.TestCase):
    def setUp(self):
        clear_candidate_cache()

    def tearDown(self):
        clear_candidate_cache()

    # ─── F1 · P1: Keep free-only and other hard filters hard ───────────────────

    def test_f1_free_only_hard_filter_no_match_returns_empty(self):
        """When catalog contains only paid models, free_only=True returns empty list, not paid or hardcoded fallback."""
        paid_candidate = ModelCandidateMetadata(
            id="lab/paid-405b", provider="nous", is_free=False, supports_tools=True
        )
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=[paid_candidate]):
            entry = {"provider": "nous", "criteria": {"free_only": True}}
            res = resolve_fallback_entry(entry)
            self.assertEqual(res, [], "Free-only rule must not relax to paid models or inject hardcoded fallbacks")

    def test_f1_vendor_filter_no_match_returns_empty(self):
        """When candidate vendor does not match criteria, returns empty list."""
        other_vendor = ModelCandidateMetadata(
            id="lab/model-a", provider="nous", vendor="lab", is_free=True, supports_tools=True
        )
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=[other_vendor]):
            entry = {"provider": "nous", "criteria": {"vendor": "google", "free_only": True}}
            res = resolve_fallback_entry(entry)
            self.assertEqual(res, [], "Vendor mismatch must return no match")

    def test_f1_require_tools_no_match_returns_empty(self):
        """When candidates lack tool support, returns empty list."""
        no_tools = ModelCandidateMetadata(
            id="lab/no-tools", provider="nous", is_free=True, supports_tools=False
        )
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=[no_tools]):
            entry = {"provider": "nous", "criteria": {"require_tools": True, "free_only": True}}
            res = resolve_fallback_entry(entry)
            self.assertEqual(res, [], "Tools requirement must not be bypassed")

    def test_f1_matching_free_candidate_succeeds(self):
        """A valid candidate matching all criteria is returned."""
        matching = ModelCandidateMetadata(
            id="lab/free-match", provider="nous", is_free=True, supports_tools=True
        )
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=[matching]):
            entry = {"provider": "nous", "criteria": {"free_only": True}}
            res = resolve_fallback_entry(entry)
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["model"], "lab/free-match")

    # ─── F2 · P1: Do not persist effective chain over stored rules ────────────

    def test_f2_cmd_fallback_remove_preserves_stored_inactive_heuristics(self):
        """Removing a static route via fallback_cmd must preserve stored inactive heuristic rules."""
        from hermes_cli.fallback_cmd import cmd_fallback_remove

        initial_config = {
            "fallback_heuristics": False,
            "fallback_providers": [
                {"provider": "nous", "criteria": {"free_only": True}},
                {"provider": "openai", "model": "gpt-4o-mini"},
            ],
        }
        saved_configs = []

        with patch("hermes_cli.config.load_config", side_effect=lambda: dict(initial_config)), \
             patch("hermes_cli.config.save_config", side_effect=saved_configs.append), \
             patch("hermes_cli.setup._curses_prompt_choice", return_value=1):
            cmd_fallback_remove(MagicMock())

        self.assertTrue(len(saved_configs) > 0)
        stored = saved_configs[-1].get("fallback_providers", [])
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0], {"provider": "nous", "criteria": {"free_only": True}})

    # ─── F3 · P2: Make normalization of materialized entries idempotent ───────

    def test_f3_normalization_idempotent_materialized_entries(self):
        """Calling normalization on materialized entries must preserve cardinality and identities."""
        candidates = [
            ModelCandidateMetadata(id=f"lab/model-{i}", provider="nous", is_free=True, supports_tools=True)
            for i in range(1, 4)
        ]
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=candidates):
            cfg = {
                "fallback_heuristics": True,
                "fallback_providers": [{"heuristic": "free", "max_candidates": 3}],
            }
            pass1 = get_fallback_chain(cfg)
            self.assertEqual(len(pass1), 3)

            pass2 = _iter_fallback_entries(pass1, config=cfg)
            self.assertEqual(len(pass2), 3)
            self.assertEqual([e["model"] for e in pass1], [e["model"] for e in pass2])

            pass3 = _iter_fallback_entries(pass2, config=cfg)
            self.assertEqual(len(pass3), 3)

    # ─── F4 · P2: Preserve absent effort instead of inventing override ────────

    def test_f4_absent_effort_preserves_per_model_override(self):
        """Heuristic route with no effort specified must respect config reasoning_overrides."""
        cfg = {
            "agent": {
                "reasoning_overrides": {
                    "lab/model-30b:free": "none",
                }
            }
        }
        entry = {
            "model": "lab/model-30b:free",
            "provider": "nous",
            "_is_heuristic": True,
        }
        res = resolve_fallback_entry_reasoning_config(cfg, "lab/model-30b:free", entry)
        self.assertEqual(res, {"enabled": False}, "Absent effort in heuristic route must respect per-model override")

    # ─── F5 · P2: Preserve YAML false through effort extraction ───────────────

    def test_f5_preserve_yaml_false(self):
        """reasoning_effort: False must resolve to disabled, not None or default."""
        with patch("hermes_cli.config.load_config", return_value={}):
            agent = SimpleNamespace(model="stepfun/step-3.7-flash:free", reasoning_config=None)
            reresolve_fallback_reasoning_config(agent, {"reasoning_effort": False})
            self.assertEqual(agent.reasoning_config, {"enabled": False})

            agent2 = SimpleNamespace(model="stepfun/step-3.7-flash:free", reasoning_config=None)
            reresolve_fallback_reasoning_config(agent2, {"criteria": {"reasoning_effort": False}})
            self.assertEqual(agent2.reasoning_config, {"enabled": False})

    # ─── F6 · P2: Carry explicit native intent through provider wire hook ──────

    @staticmethod
    def _get_provider_fixture(name: str):
        """Retrieve provider profile via get_provider_profile, falling back to repo-relative module spec."""
        try:
            from providers import get_provider_profile

            profile = get_provider_profile(name)
            if profile is not None:
                return profile
        except Exception:
            pass

        repo_root = Path(__file__).resolve().parents[2]
        plugin_init = repo_root / "plugins" / "model-providers" / name / "__init__.py"
        if plugin_init.exists():
            spec = importlib.util.spec_from_file_location(
                f"_hermes_test_{name.replace('-', '_')}",
                plugin_init,
                submodule_search_locations=[str(plugin_init.parent)],
            )
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return getattr(mod, name.replace("-", "_"), None)
        return None

    def test_f6_nous_wire_hook_omits_reasoning_on_native_intent(self):
        """NousProfile.build_api_kwargs_extras omits reasoning on explicit native intent, but fills medium on None."""
        nous = self._get_provider_fixture("nous")
        self.assertIsNotNone(nous, "nous provider profile must load")

        extra, top = nous.build_api_kwargs_extras(reasoning_config={"native": True}, supports_reasoning=True)
        self.assertEqual((extra, top), ({}, {}), "Explicit native must omit reasoning kwargs")

        extra_unset, _ = nous.build_api_kwargs_extras(reasoning_config=None, supports_reasoning=True)
        self.assertEqual(extra_unset, {"reasoning": {"enabled": True, "effort": "medium"}})

    def test_f6_openrouter_wire_hook_omits_reasoning_on_native_intent(self):
        """OpenRouterProfile.build_api_kwargs_extras omits reasoning on explicit native intent."""
        openrouter = self._get_provider_fixture("openrouter")
        self.assertIsNotNone(openrouter, "openrouter provider profile must load")

        extra, _ = openrouter.build_api_kwargs_extras(
            reasoning_config={"native": True}, supports_reasoning=True, model="openai/gpt-5.6"
        )
        self.assertNotIn("reasoning", extra)

    # ─── F7 · P2: Apply fallback effort before AIAgent exists ─────────────────

    def test_f7_pre_agent_fallback_effort_applied(self):
        """resolve_fallback_entry_reasoning_config resolves effort from selected fallback entry."""
        cfg = {"agent": {"reasoning_effort": "high"}}
        entry = {"model": "lab/fallback", "reasoning_effort": "none"}
        self.assertEqual(resolve_fallback_entry_reasoning_config(cfg, "lab/fallback", entry), {"enabled": False})

        entry_low = {"model": "lab/fallback", "reasoning_effort": "low"}
        self.assertEqual(
            resolve_fallback_entry_reasoning_config(cfg, "lab/fallback", entry_low),
            {"enabled": True, "effort": "low"},
        )

    def test_f7_gateway_policy_pre_agent_fallback_captures_reasoning_config(self):
        """Gateway launch-policy path (used by CLI & `hermes -z` oneshot) applies fallback entry effort."""
        from gateway.session_policy import LocalSessionPolicy

        policy = SimpleNamespace(
            follows_profile=False,
            reasoning_config={"enabled": True, "effort": "high"},
            model="primary/model",
            config=lambda: {"agent": {"reasoning_effort": "high"}},
        )
        runner = SimpleNamespace(_peek_session_state=lambda key: None)
        fb_entry = {"provider": "openrouter", "model": "lab/fallback:free", "reasoning_effort": "none"}

        rc = LocalSessionPolicy.current_reasoning_config(
            policy, runner, "session-1", fallback_entry=fb_entry, model="lab/fallback:free"
        )
        self.assertEqual(rc, {"enabled": False})

        # Heuristic entry defaults to native rather than inheriting global high
        heur_entry = {"provider": "nous", "model": "lab/fallback:free", "_is_heuristic": True}
        rc_heur = LocalSessionPolicy.current_reasoning_config(
            policy, runner, "session-1", fallback_entry=heur_entry, model="lab/fallback:free"
        )
        self.assertEqual(rc_heur, {"native": True})

    # ─── F8 · P1: Candidate cache is profile-scoped ────────────────────────────

    def test_f8_candidate_cache_profile_scoped(self):
        """Candidate cache must be isolated per active profile (hermes_home_key)."""
        dir_a = Path(tempfile.mkdtemp(prefix="profile_a_"))
        dir_b = Path(tempfile.mkdtemp(prefix="profile_b_"))

        cand_a = ModelCandidateMetadata(id="model-a-free", provider="nous", is_free=True)
        cand_b = ModelCandidateMetadata(id="model-b-free", provider="nous", is_free=True)

        tok_a = set_hermes_home_override(dir_a)
        try:
            with patch("hermes_cli.fallback_heuristics._gather_nous_candidates", return_value={"model-a-free": cand_a}):
                res_a = get_candidate_models(provider="nous", force_refresh=False)
                self.assertEqual([c.id for c in res_a], ["model-a-free"])

            reset_hermes_home_override(tok_a)
            tok_b = set_hermes_home_override(dir_b)
            try:
                with patch("hermes_cli.fallback_heuristics._gather_nous_candidates", return_value={"model-b-free": cand_b}):
                    res_b = get_candidate_models(provider="nous", force_refresh=False)
                    self.assertEqual([c.id for c in res_b], ["model-b-free"])
            finally:
                reset_hermes_home_override(tok_b)

            tok_a2 = set_hermes_home_override(dir_a)
            try:
                res_a2 = get_candidate_models(provider="nous", force_refresh=False)
                self.assertEqual([c.id for c in res_a2], ["model-a-free"])
            finally:
                reset_hermes_home_override(tok_a2)
        except Exception:
            try:
                reset_hermes_home_override(tok_a)
            except Exception:
                pass
            raise

    # ─── F9 · P2: Per-model native/default/auto stops before global effort ─────

    def test_f9_per_model_native_stops_before_global_effort(self):
        """per-model override 'native'/'default'/'auto' must resolve to native dict and stop before global effort."""
        cfg = {
            "agent": {
                "reasoning_effort": "high",
                "reasoning_overrides": {
                    "provider/test-native": "native",
                    "provider/test-default": "default",
                    "provider/test-auto": "auto",
                },
            }
        }
        for model in ("provider/test-native", "provider/test-default", "provider/test-auto"):
            rc = resolve_reasoning_config(cfg, model)
            self.assertEqual(rc, {"native": True}, f"{model} must resolve to native dict, not global high")

    # ─── F10 · P1: Nous heuristic metadata uses established resolver ───────────

    def test_f10_nous_metadata_laguna_context_window(self):
        """poolside/laguna-s-2.1:free must resolve to verified 262,144 context, not synthetic 8,192."""
        laguna_catalog = {
            "poolside/laguna-s-2.1:free": {
                "context_length": 262144,
                "name": "Poolside: Laguna S 2.1 (free)",
                "pricing": {"prompt": "0", "completion": "0"},
            }
        }
        with patch("agent.model_metadata.fetch_model_metadata", return_value=laguna_catalog), \
             patch("agent.models_dev.lookup_models_dev_context", return_value=None):
            meta = enrich_model_metadata("poolside/laguna-s-2.1:free", provider="nous")
            self.assertEqual(meta.context_window, 262144)

    # ─── F11 · P2: Static fallback reasoning semantics preserved ──────────────

    def test_f11_static_fallback_inherits_global_effort(self):
        """Static fallback route with no entry effort must inherit global agent.reasoning_effort."""
        cfg = {"agent": {"reasoning_effort": "high"}}
        static_entry = {"provider": "openrouter", "model": "google/gemini-2.5-flash"}
        rc = resolve_fallback_entry_reasoning_config(cfg, "google/gemini-2.5-flash", static_entry)
        self.assertEqual(rc, {"enabled": True, "effort": "high"}, "Static fallback must inherit global effort")

        heuristic_entry = {"provider": "nous", "model": "stepfun/step-3.7-flash:free", "_is_heuristic": True}
        rc_heur = resolve_fallback_entry_reasoning_config(cfg, "stepfun/step-3.7-flash:free", heuristic_entry)
        self.assertEqual(rc_heur, {"native": True}, "Heuristic route must default to native default")

    # ─── P3: get_candidate_models tolerates base_url=None ─────────────────────

    def test_p3_get_candidate_models_tolerates_none_base_url(self):
        """get_candidate_models must not crash with AttributeError when base_url=None."""
        cand = ModelCandidateMetadata(id="model-free", provider="nous", is_free=True)
        with patch("hermes_cli.fallback_heuristics._gather_nous_candidates", return_value={"model-free": cand}):
            res = get_candidate_models(provider="nous", base_url=None, force_refresh=True)
            self.assertEqual([c.id for c in res], ["model-free"])

    # ─── N1 · P2: Global default parses to None & transport normalizes native ──

    def test_n1_global_default_parses_to_none_and_per_model_stops_before_global(self):
        """Global 'default' parses to None, while per-model override 'default' returns native dict."""
        self.assertIsNone(parse_reasoning_effort("default"))
        self.assertEqual(parse_reasoning_effort({"native": True}), {"native": True})

        cfg_global_default = {"agent": {"reasoning_effort": "default"}}
        self.assertIsNone(resolve_reasoning_config(cfg_global_default, "google/gemini-2.5-pro"))

        cfg_per_model_override = {
            "agent": {
                "reasoning_effort": "high",
                "reasoning_overrides": {"google/gemini-2.5-pro": "default"},
            }
        }
        self.assertEqual(
            resolve_reasoning_config(cfg_per_model_override, "google/gemini-2.5-pro"),
            {"native": True},
        )

        from agent.gemini_model_family import build_gemini_thinking_config
        self.assertIsNone(build_gemini_thinking_config("google/gemini-2.5-pro", {"native": True}))
        self.assertIsNone(build_gemini_thinking_config("google/gemini-2.5-pro", {"effort": "default"}))

    def test_n1_transport_normalizes_native_intent_per_profile(self):
        """Chat completions transport normalizes native reasoning_config to None for profiles other than nous/openrouter."""
        from agent.transports.chat_completions import ChatCompletionsTransport
        from providers.base import ProviderProfile

        transport = ChatCompletionsTransport()
        test_profile = ProviderProfile(name="zai")
        built = transport.build_kwargs("glm-5", [], None, provider_profile=test_profile, reasoning_config={"native": True})
        self.assertNotIn("thinking", built.get("extra_body", {}))

    # ─── N2 · P2: Pre-agent fallback reasoning on Gateway and TUI paths ─────────

    def test_n2_gateway_pre_agent_fallback_reasoning_propagated(self):
        """Gateway pre-agent fallback carries _fallback_entry and resolves reasoning config from it."""
        from gateway.run_config_loaders import GatewayConfigLoadersMixin

        entry = {"provider": "nous", "model": "stepfun/step-3.7-flash:free", "_is_heuristic": True}
        loaders = GatewayConfigLoadersMixin()
        loaders._peek_session_state = lambda key: None
        loaders._resolve_session_key_or_none = lambda src, skey: None

        cfg = {"agent": {"reasoning_effort": "high"}}
        with patch("gateway.run._load_gateway_config", return_value=cfg):
            rc = loaders._resolve_session_reasoning_config(model="stepfun/step-3.7-flash:free", fallback_entry=entry)
            self.assertEqual(rc, {"native": True}, "Heuristic route must resolve to native default, not global high")

            static_entry = {"provider": "nous", "model": "stepfun/step-3.7-flash:free", "reasoning_effort": "low"}
            rc_low = loaders._resolve_session_reasoning_config(
                model="stepfun/step-3.7-flash:free", fallback_entry=static_entry
            )
            self.assertEqual(rc_low, {"enabled": True, "effort": "low"}, "Explicit entry effort must be honored")

    def test_n2_tui_pre_agent_fallback_entry_attached_and_resolved(self):
        """TUI _resolve_runtime_with_fallback attaches _fallback_entry."""
        from hermes_cli.auth import AuthError
        from tui_gateway import server

        fallback_entry = {"provider": "openrouter", "model": "test/model:free", "reasoning_effort": "low"}
        with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=[AuthError("auth fail"), {"provider": "openrouter"}]), \
             patch.object(server, "_load_fallback_model", return_value=[fallback_entry]):
            res = server._resolve_runtime_with_fallback()
            self.assertTrue(res.used_fallback)
            self.assertEqual(res.runtime.get("_fallback_entry"), fallback_entry)

    # ─── N3 · P2: supports_tools default False and context window not 256k ─────

    def test_n3_supports_tools_default_false_and_context_window_no_fake_256k(self):
        """ModelCandidateMetadata defaults supports_tools to False and unknown context window is 0."""
        cand = ModelCandidateMetadata(id="unknown/unseen-model")
        self.assertFalse(cand.supports_tools)

        with patch("agent.model_metadata.fetch_model_metadata", return_value={}), \
             patch("agent.models_dev.lookup_models_dev_context", return_value=None):
            meta = enrich_model_metadata("completely-unknown-custom-slug-9999", provider="custom")
        self.assertEqual(meta.context_window, 0, "Unknown context window must not default to 256k")

        from hermes_cli.fallback_heuristics import _key_greatest_context
        c_known = ModelCandidateMetadata(id="known", context_window=200000)
        c_unknown = ModelCandidateMetadata(id="unknown", context_window=0)
        self.assertGreater(_key_greatest_context(c_known), _key_greatest_context(c_unknown))

    # ─── N4 · P2: Editor and runtime divergence over legacy fallback_model ─────

    def test_n4_stored_fallback_rules_and_write_chain_preserves_both_keys(self):
        """get_stored_fallback_rules reads both keys, marking legacy with _from_fallback_model, and _write_chain preserves both."""
        from hermes_cli.fallback_cmd import _write_chain, cmd_fallback_clear

        cfg = {
            "fallback_providers": [{"provider": "p1", "model": "m1"}],
            "fallback_model": [{"provider": "p2", "model": "m2"}],
        }
        rules = get_stored_fallback_rules(cfg)
        self.assertEqual(len(rules), 2)
        self.assertFalse(rules[0].get("_from_fallback_model", False))
        self.assertTrue(rules[1].get("_from_fallback_model", False))

        _write_chain(cfg, rules)
        self.assertEqual(cfg["fallback_providers"], [{"provider": "p1", "model": "m1"}])
        self.assertEqual(cfg["fallback_model"], [{"provider": "p2", "model": "m2"}])

        remaining = [r for r in rules if r["model"] != "m1"]
        _write_chain(cfg, remaining)
        self.assertEqual(cfg["fallback_providers"], [])
        self.assertEqual(cfg["fallback_model"], [{"provider": "p2", "model": "m2"}])

        with patch("hermes_cli.config.load_config", return_value=cfg), \
             patch("builtins.input", return_value="y"), \
             patch("hermes_cli.config.save_config"):
            cmd_fallback_clear(SimpleNamespace())
            self.assertEqual(cfg.get("fallback_providers"), [])
            self.assertNotIn("fallback_model", cfg)

    # ─── N5 · P2: Curated OpenRouter emergency list removed ───────────────────

    def test_n5_curated_openrouter_emergency_removed_on_empty_catalog(self):
        """When all OpenRouter catalog sources fail/empty, returns empty dict without curated models."""
        from hermes_cli.fallback_heuristics import _gather_openrouter_candidates

        with patch("hermes_cli.fallback_heuristics._load_openrouter_live_catalog", return_value={}), \
             patch("hermes_cli.fallback_heuristics._load_openrouter_static_catalog", return_value={}), \
             patch("hermes_cli.fallback_heuristics._load_openrouter_disk_catalog", return_value={}):
            res = _gather_openrouter_candidates("openrouter")
            self.assertEqual(res, {})

    # ─── N6 · P2: Disabled static entry pops criteria & checks provenance ──────

    def test_n6_disabled_static_entry_pops_criteria_and_checks_provenance(self):
        """When heuristics disabled, static entry retains model and pops criteria/heuristic."""
        entry = {"provider": "nous", "model": "static-model", "criteria": {"free_only": True}}
        cfg = {"fallback_heuristics": False, "agent": {"reasoning_effort": "high"}}
        entries = _iter_fallback_entries([entry], config=cfg)
        self.assertEqual(len(entries), 1)
        self.assertNotIn("criteria", entries[0])
        self.assertNotIn("heuristic", entries[0])

        rc = resolve_fallback_entry_reasoning_config(cfg, "static-model", entries[0])
        self.assertEqual(rc, {"enabled": True, "effort": "high"}, "Static entry must not be classified as heuristic")

    # ─── N7 · P2: Delegation-scoped chains retain heuristics flag ─────────────

    def test_n7_scoped_fallback_chain_inherits_real_config_heuristics_flag(self):
        """scoped_fallback_chain inherits fallback_heuristics setting from config."""
        declared = [{"provider": "nous", "criteria": {"free_only": True}}]
        cfg = {"fallback_heuristics": True}
        cand = ModelCandidateMetadata(id="lab/free-match", provider="nous", is_free=True, supports_tools=True)
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=[cand]):
            chain = scoped_fallback_chain(None, declared, pinned=False, owner="subagent", config=cfg)
            self.assertIsNotNone(chain)
            self.assertEqual(chain[0]["model"], "lab/free-match")

    # ─── N8 · P2: Live catalog negative caching ───────────────────────────────

    def test_n8_candidate_negative_caching(self):
        """Empty candidate results are negatively cached with _CANDIDATE_NEGATIVE_CACHE_TTL."""
        clear_candidate_cache()
        with patch("hermes_cli.fallback_heuristics._gather_generic_candidates", return_value={}):
            res = get_candidate_models(provider="empty-provider", force_refresh=False)
            self.assertEqual(res, [])

            from hermes_cli.fallback_heuristics import _CANDIDATE_CACHE
            self.assertTrue(any("empty-provider" in k for k in _CANDIDATE_CACHE))

    # ─── N9 · P3: Unknown sizes sorting & cross-vendor latest ─────────────────

    def test_n9_unknown_size_sorting_and_cross_vendor_latest(self):
        """Unknown param size ranks above nano (<1.0B) and dateless models do not sort by cross-vendor version tuple."""
        from hermes_cli.fallback_heuristics import _key_largest_params, _key_latest

        cand_nano = ModelCandidateMetadata(id="nano-0.5b", param_size_b=0.5)
        cand_unknown_size = ModelCandidateMetadata(id="unknown-size", param_size_b=None)
        self.assertGreater(_key_largest_params(cand_unknown_size), _key_largest_params(cand_nano))

        cand_v9_no_date = ModelCandidateMetadata(id="vendor-a/model-v9", version_tuple=(9, 0))
        cand_v1_no_date = ModelCandidateMetadata(id="vendor-b/model-v1", version_tuple=(1, 0))
        self.assertEqual(_key_latest(cand_v9_no_date)[:3], (0.0, 0.0, (0,)))
        self.assertEqual(_key_latest(cand_v1_no_date)[:3], (0.0, 0.0, (0,)))

    # ─── N10 · P3: Assertions test real wiring offline ────────────────────────

    def test_n10_tui_make_agent_pre_agent_fallback_wiring_contract(self):
        """TUI _make_agent resolves reasoning_config from _fallback_entry rather than global high."""
        from hermes_cli.auth import AuthError
        from tui_gateway import server

        cfg = {"agent": {"reasoning_effort": "high"}, "model": {"provider": "openai-codex", "default": "gpt-5.6-sol"}}
        fallback_entry = {"provider": "openrouter", "model": "lab/fallback:free", "reasoning_effort": "none", "api_key": "fb"}

        # Unwired baseline would inherit global high:
        unwired_rc = resolve_reasoning_config(cfg, fallback_entry["model"])
        self.assertEqual(unwired_rc, {"enabled": True, "effort": "high"})

        class _StubAgent:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        def _fake_resolve(**kwargs):
            if kwargs.get("requested") != "openrouter":
                raise AuthError("expired")
            return {"api_key": "fb", "base_url": "https://openrouter.ai/api/v1", "provider": "openrouter", "api_mode": "chat_completions"}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "config.yaml").write_text(
                "model:\n  default: gpt-5.6-sol\n  provider: openai-codex\nagent:\n  reasoning_effort: high\n",
                encoding="utf-8",
            )
            tok = set_hermes_home_override(tmp_path)
            try:
                with patch.object(server, "_hermes_home", tmp_path), \
                     patch.object(server, "_get_db", return_value=None), \
                     patch.object(server, "_load_fallback_model", return_value=[fallback_entry]), \
                     patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=_fake_resolve), \
                     patch("run_agent.AIAgent", _StubAgent):
                    agent = server._make_agent("sid-1", "key-1", context_cwd_is_launch_artifact=False)
            finally:
                reset_hermes_home_override(tok)
            self.assertNotEqual(agent.kwargs.get("reasoning_config"), unwired_rc)
            self.assertEqual(agent.kwargs.get("reasoning_config"), {"enabled": False})
            self.assertNotIn("_fallback_entry", agent.kwargs)


if __name__ == "__main__":
    unittest.main()
