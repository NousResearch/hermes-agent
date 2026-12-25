"""Tests for opt-in LazySweep_q eviction-aware rent-or-buy proactive pruning (arXiv:2612.28038).

Covers:
  - Unit contracts: rent accumulation, deepest-suffix cut scan, Corollary-1 eviction factor q,
    EWMA cache-hit observation stability, config parsing/validation, and default "fixed" parity.
  - Hypothesis property invariants: rent monotonicity, cut-index bounds, Corollary-1 monotonicity,
    and Theorem-2 rent-or-buy competitive ratio on randomized multi-turn sessions.
  - Temp-HERMES_HOME E2E: real ``prune_tool_results_only`` + SQLite in-place row rewrite +
    byte-exact ``cache/pruned/`` archival under ``proactive_prune_policy="lazysweep"``.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent.context_compressor import ContextCompressor, _DB_PERSISTED_MARKER
from agent.context_compressor_lazysweep import (
    DEFAULT_CLOUD_LINEAR_KAPPA,
    LazySweepCostModel,
    LazySweepState,
    PROACTIVE_PRUNE_POLICY_FIXED,
    PROACTIVE_PRUNE_POLICY_LAZYSWEEP,
    PrunableSegment,
    cost_model_for_route,
    is_local_serving_route,
    parse_proactive_prune_policy,
)
from agent.turn_usage import record_response_usage
from hermes_cli.config import validate_config_structure
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.gateway.fixtures.storage_handles import storage_handle


def _round(i: int, content: str, name: str = "read_file") -> list[dict]:
    cid = f"call_{i}"
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps({"path": f"f{i}.py"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": cid, "content": content},
    ]


def _transcript(n: int = 8, chars: int = 12_000) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read files"}]
    for i in range(n):
        body = f"line {i}\n" + (chr(65 + (i % 26)) * chars)
        msgs += _round(i, body)
    return msgs


def _archive_path(stub: str) -> Path:
    return Path(os.path.expanduser(stub.rsplit("full result: ", 1)[1]))


def _make_compressor(
    *,
    db=None,
    policy: str = PROACTIVE_PRUNE_POLICY_LAZYSWEEP,
    proactive_prune_tokens: int = 0,
    proactive_prune_min_result_chars: int = 1_000,
    proactive_prune_min_reclaim_tokens: int = 4_096,
    protect_first_n: int = 2,
    protect_last_n: int = 4,
    model: str = "test-model",
    provider: str | None = None,
    base_url: str | None = None,
) -> ContextCompressor:
    with patch("agent.context_compressor.get_model_context_length", return_value=1_000_000):
        c = ContextCompressor(
            model=model,
            provider=provider,
            base_url=base_url,
            quiet_mode=True,
            protect_first_n=protect_first_n,
            protect_last_n=protect_last_n,
            proactive_prune_tokens=proactive_prune_tokens,
            proactive_prune_min_result_chars=proactive_prune_min_result_chars,
            proactive_prune_min_reclaim_tokens=proactive_prune_min_reclaim_tokens,
            proactive_prune_policy=policy,
        )
    if db is not None:
        c.bind_session_state(session_db=db, session_id="ls-e2e-session", persistence=db)
    return c


class TestLazySweepUnit:
    def test_rent_accumulates_until_break_even_and_resets_after_sweep(self):
        # Linear kappa=5: r=1, buy_cost = (5 - 1) * retained = 4 * retained.
        state = LazySweepState(cost_model=LazySweepCostModel(linear_kappa=5.0))
        live_tokens = [500, 100, 1000]  # seg 1 is dead (full=600, stub=100, reclaim=500)
        dead = [PrunableSegment(index=1, key="tc:1", full_tokens=600, stub_tokens=100)]

        # Retained behind cut 1 is 100 + 1000 = 1100 -> buy_cost = 4 * 1100 = 4400.
        # Each turn adds 500 rent; break-even needs 9 turns (9 * 500 = 4500 >= 4400).
        for turn in range(8):
            decision = state.select_cut_index(live_tokens, dead)
            assert not decision.should_sweep, f"swept too early at turn {turn}"
            assert decision.cut_index is None
            state.accumulate_rent(dead, total_live_tokens=sum(live_tokens))
            assert state.rent_for("tc:1") == pytest.approx(500.0 * (turn + 1))

        decision = state.select_cut_index(live_tokens, dead)
        assert decision.should_sweep
        assert decision.cut_index == 1
        assert decision.cumulative_rent == pytest.approx(4500.0)
        assert decision.buy_cost == pytest.approx(4400.0)
        assert decision.swept_keys == ("tc:1",)

        state.record_sweep(decision.cut_index, decision.swept_keys, expected_cached_prefix_tokens=decision.prefix_before_cut)
        assert state.rent_for("tc:1") == 0.0
        assert not hasattr(state, "watermark_index")
        assert state.sweep_count == 1

    def test_deepest_suffix_cut_selects_later_cut_when_only_tail_breaks_even(self):
        state = LazySweepState(cost_model=LazySweepCostModel(linear_kappa=5.0))
        # Layout: [sys(500), dead_early(stub=50), huge_live_middle(10_000), dead_late(stub=50), tail(100)]
        # Cut at index 1 has retained=10_200 -> buy_cost=40_800.
        # Cut at index 3 has retained=150 -> buy_cost=600.
        live_tokens = [500, 50, 10_000, 50, 100]
        dead = [
            PrunableSegment(index=1, key="tc:early", full_tokens=250, stub_tokens=50),   # reclaim=200
            PrunableSegment(index=3, key="tc:late", full_tokens=1050, stub_tokens=50),   # reclaim=1000
        ]
        decision = state.select_cut_index(live_tokens, dead)
        assert decision.should_sweep
        assert decision.cut_index == 3
        assert decision.prefix_before_cut == 10_550
        assert decision.retained_after_cut == 150
        assert decision.swept_keys == ("tc:late",)
        assert decision.unswept_segments == (("tc:early", 200),)

        # Algorithm 1 step 5: unswept dead segments strictly before cut_index must accrue
        # current-call rent while swept segments at/after cut_index are cleared.
        state.record_sweep(
            decision.cut_index,
            decision.swept_keys,
            expected_cached_prefix_tokens=decision.prefix_before_cut,
            unswept_segments=decision.unswept_segments,
            rent_rate=decision.rent_rate,
        )
        assert state.rent_for("tc:early") == pytest.approx(200.0)
        assert state.rent_for("tc:late") == 0.0

    def test_compressor_partial_sweep_accrues_rent_for_unswept_dead_prefix(self):
        # Reviewer reproduction through _apply_lazysweep_gate + _finalize_lazysweep_commit:
        # linear_kappa=5, early dead g=200 at index 1, late dead g=1000 at index 3 -> sweep cut 3.
        compressor = _make_compressor(policy=PROACTIVE_PRUNE_POLICY_LAZYSWEEP)
        compressor._lazysweep().cost_model = LazySweepCostModel(linear_kappa=5.0)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "tool_call_id": "early", "content": "E" * 1000},
            {"role": "assistant", "content": "M" * 40_000},
            {"role": "tool", "tool_call_id": "late", "content": "L" * 4200},
            {"role": "user", "content": "tail"},
        ]
        pruned_msgs = [
            messages[0],
            {"role": "tool", "tool_call_id": "early", "content": "stub_e"},
            messages[2],
            {"role": "tool", "tool_call_id": "late", "content": "stub_l"},
            messages[4],
        ]
        token_map = {
            "sys": 500,
            "E" * 1000: 250,
            "stub_e": 50,
            "M" * 40_000: 10_000,
            "L" * 4200: 1050,
            "stub_l": 50,
            "tail": 100,
        }
        with patch("agent.context_compressor._estimate_msg_budget_tokens", side_effect=lambda m: token_map[m["content"]]):
            sliced, changed, decision = compressor._apply_lazysweep_gate(
                messages, pruned_msgs, before=11_900, current_tokens=11_900,
            )
            assert decision is not None and decision.should_sweep
            assert decision.cut_index == 3
            assert changed == 1
            assert sliced[1] is messages[1]
            assert sliced[3] is pruned_msgs[3]

            compressor._finalize_lazysweep_commit(messages, sliced, decision)
        assert compressor._lazysweep().rent_for("tc:early") == pytest.approx(200.0)
        assert compressor._lazysweep().rent_for("tc:late") == 0.0

    def test_rent_rate_exact_eq4_derivative_at_q_0_half_and_1(self):
        model = LazySweepCostModel()
        u, out, ctx = 512, 256.0, 70_000

        # Exact Eq. 4 derivative: lam*(1-q) + alpha*q + alpha2*(u + q*(2-q)*ctx) + gamma*out
        for q in (0.0, 0.5, 1.0):
            expected = (
                model.lam_ms * (1.0 - q)
                + model.alpha_ms * q
                + model.alpha2_ms * (u + q * (2.0 - q) * ctx)
                + model.gamma_ms * out
            )
            assert model.rent_rate(u, out, eviction_q=q, ctx_tokens=ctx) == pytest.approx(expected, rel=1e-12, abs=1e-15)

        # Boundary identities: q=0 -> lam + alpha2*u + gamma*out; q=1 -> alpha + alpha2*(u + ctx) + gamma*out.
        assert model.rent_rate(u, out, eviction_q=0.0, ctx_tokens=ctx) == pytest.approx(
            model.lam_ms + model.alpha2_ms * u + model.gamma_ms * out, rel=1e-12, abs=1e-15,
        )
        assert model.rent_rate(u, out, eviction_q=1.0, ctx_tokens=ctx) == pytest.approx(
            model.alpha_ms + model.alpha2_ms * (u + ctx) + model.gamma_ms * out, rel=1e-12, abs=1e-15,
        )

    def test_cost_model_auto_selection_for_local_vs_cloud_routes(self):
        # Local/LAN serving routes select Lemma-2 latency coefficients (linear_kappa=None).
        for provider, base_url in (
            ("custom", "http://localhost:8080/v1"),
            ("custom", "http://127.0.0.1:8000/v1"),
            ("custom", "http://[::1]:11434/v1"),
            ("custom", "http://192.168.1.42:8080/v1"),
            ("custom", "http://10.0.0.5:8000/v1"),
            ("ollama", None),
            ("vllm", None),
            ("llama", None),
            ("flare", None),
            ("sglang", None),
            ("lmstudio", None),
        ):
            assert is_local_serving_route(provider=provider, base_url=base_url)
            cm = cost_model_for_route("qwen3-32b", provider=provider, base_url=base_url)
            assert cm.linear_kappa is None

        # Cloud/billed API routes derive exact kappa = input_rate / cache_read_rate from usage_pricing.
        assert cost_model_for_route("claude-sonnet-4-6", provider="anthropic").linear_kappa == pytest.approx(10.0)
        assert cost_model_for_route("claude-opus-5-6", provider="anthropic").linear_kappa == pytest.approx(20.0)
        assert cost_model_for_route("gpt-4.1", provider="openai").linear_kappa == pytest.approx(4.0)
        assert cost_model_for_route("gpt-4o", provider="openai").linear_kappa == pytest.approx(2.0)
        assert cost_model_for_route("anthropic/claude-sonnet-4-6", provider="openrouter").linear_kappa == pytest.approx(10.0)
        assert cost_model_for_route("openai/gpt-4.1", provider="openrouter").linear_kappa == pytest.approx(4.0)
        assert cost_model_for_route("gemini-3-pro-preview", provider="google").linear_kappa == pytest.approx(10.0)
        assert cost_model_for_route("deepseek-v4-flash", provider="deepseek").linear_kappa == pytest.approx(50.0)

        # Unknown cloud models fall back cleanly by provider / general cloud default.
        assert cost_model_for_route("claude-future-x", provider="anthropic").linear_kappa == pytest.approx(10.0)
        assert cost_model_for_route("gpt-future-x", provider="openai").linear_kappa == pytest.approx(4.0)
        assert cost_model_for_route("unknown-vendor/model-x", provider="openrouter").linear_kappa == pytest.approx(
            DEFAULT_CLOUD_LINEAR_KAPPA
        )

        # ContextCompressor auto-wires cost_model from its route and refreshes it on state reset.
        local_cc = _make_compressor(model="qwen3", provider="custom", base_url="http://127.0.0.1:8080/v1")
        assert local_cc._lazysweep().cost_model.linear_kappa is None
        local_cc.provider, local_cc.base_url, local_cc.model = "anthropic", "https://api.anthropic.com", "claude-sonnet-4-6"
        local_cc._reset_lazysweep_state()
        assert local_cc._lazysweep().cost_model.linear_kappa == pytest.approx(10.0)

    @pytest.mark.parametrize("q", [0.0, 0.25, 0.5, 0.85, 1.0])
    def test_corollary_1_eviction_factor_scales_buy_cost_and_rent_rate(self, q: float):
        model = LazySweepCostModel()
        buy_q = model.sweep_price(retained_after_cut=8_000, prefix_before_cut=16_000, eviction_q=q)
        buy_0 = model.sweep_price(retained_after_cut=8_000, prefix_before_cut=16_000, eviction_q=0.0)
        assert buy_q == pytest.approx(buy_0 * (1.0 - q))

        rate_q = model.rent_rate(uncached_tokens=512, output_tokens=256.0, eviction_q=q, ctx_tokens=24_000)
        rate_0 = model.rent_rate(uncached_tokens=512, output_tokens=256.0, eviction_q=0.0, ctx_tokens=24_000)
        assert rate_q >= rate_0
        if q == 1.0:
            assert buy_q == 0.0
            state = LazySweepState(cost_model=model)
            dead = [PrunableSegment(index=1, key="tc:1", full_tokens=2000, stub_tokens=50)]
            decision = state.select_cut_index([500, 50, 5000], dead, eviction_q=1.0)
            assert decision.should_sweep and decision.cut_index == 1

    def test_higher_eviction_q_triggers_sweep_in_fewer_turns(self):
        def turns_until_sweep(q: float) -> int:
            state = LazySweepState(cost_model=LazySweepCostModel())
            live = [1000, 100, 12_000]
            dead = [PrunableSegment(index=1, key="tc:1", full_tokens=4_100, stub_tokens=100)]
            for turn in range(1, 500):
                d = state.select_cut_index(live, dead, uncached_tokens=512, eviction_q=q)
                if d.should_sweep:
                    return turn
                state.accumulate_rent(dead, uncached_tokens=512, total_live_tokens=sum(live), eviction_q=q)
            return 500

        t_values = [turns_until_sweep(q) for q in (0.0, 0.25, 0.5, 0.85, 1.0)]
        assert t_values[0] > t_values[-1] == 1
        assert all(a >= b for a, b in itertools.pairwise(t_values))

    def test_ewma_observe_cache_hit_stability_and_absent_telemetry_default(self):
        state = LazySweepState(eviction_ewma_alpha=0.3)
        # Missing cached_tokens leaves q safely at 0.0.
        assert state.observe_cache_hit(prompt_tokens=10_000, cached_tokens=None, output_tokens=120) == 0.0
        assert state.eviction_observations == 0
        assert state.mean_output_tokens == pytest.approx(120.0)

        # Turn 2: expected=10_000, cached=10_000 -> instant_q=0.0.
        assert state.observe_cache_hit(prompt_tokens=12_000, cached_tokens=10_000, output_tokens=280) == 0.0
        assert state.eviction_observations == 1
        assert state.mean_output_tokens == pytest.approx(200.0)

        # Sustained 50% eviction converges smoothly toward 0.5 and stays in [0, 1].
        prev_q = state.eviction_q
        for _ in range(20):
            q = state.observe_cache_hit(prompt_tokens=15_000, cached_tokens=6_000, expected_cached_tokens=12_000)
            assert 0.0 <= q <= 1.0
            assert q >= prev_q
            prev_q = q
        assert state.eviction_q == pytest.approx(0.5, abs=1e-2)

        # Post-sweep cap prevents self-induced cache invalidation from inflating q.
        state.eviction_q = 0.0
        state.last_prompt_tokens = 20_000
        state.record_sweep(cut_index=2, swept_keys=("tc:1",), expected_cached_prefix_tokens=4_000)
        q_after = state.observe_cache_hit(prompt_tokens=12_000, cached_tokens=4_000)
        assert q_after == pytest.approx(0.0)

    def test_config_parsing_validation_and_default_fixed_parity(self, monkeypatch, tmp_path):
        assert parse_proactive_prune_policy(None) == PROACTIVE_PRUNE_POLICY_FIXED
        assert parse_proactive_prune_policy("fixed") == PROACTIVE_PRUNE_POLICY_FIXED
        assert parse_proactive_prune_policy(" LAZYSWEEP ") == PROACTIVE_PRUNE_POLICY_LAZYSWEEP
        warnings: list[str] = []
        assert parse_proactive_prune_policy("bogus", logger_fn=lambda msg, *a: warnings.append(msg % a)) == "fixed"
        assert warnings and "bogus" in warnings[0]
        assert parse_proactive_prune_policy(True) == PROACTIVE_PRUNE_POLICY_FIXED

        # validate_config_structure rejects invalid policy and accepts valid policies.
        bad_issues = validate_config_structure({"compression": {"proactive_prune_policy": "eager"}})
        assert any("compression.proactive_prune_policy" in i.message for i in bad_issues)
        good_issues = validate_config_structure({"compression": {"proactive_prune_policy": "lazysweep"}})
        assert not any("proactive_prune_policy" in i.message for i in good_issues)

        # Agent init wiring preserves default "fixed" and honors opt-in "lazysweep".
        from hermes_cli import config as config_mod

        def _build(policy_cfg: dict) -> AIAgent:
            cfg = {"compression": policy_cfg, "prompt_caching": {"cache_ttl": "5m"}, "sessions": {}, "bedrock": {}}
            monkeypatch.setattr(config_mod, "load_config", lambda: cfg)
            monkeypatch.setattr(config_mod, "load_config_readonly", lambda: cfg)
            db = storage_handle(tmp_path)
            with contextlib.redirect_stdout(io.StringIO()):
                return AIAgent(
                    base_url="https://chatgpt.com/backend-api/codex",
                    api_key="test-key",
                    provider="openai-codex",
                    model="gpt-5.5",
                    enabled_toolsets=[],
                    disabled_toolsets=[],
                    quiet_mode=True,
                    skip_memory=True,
                    persistence=db,
                    session_id="lazysweep-config-test",
                )

        default_agent = _build({})
        assert default_agent.context_compressor.proactive_prune_policy == PROACTIVE_PRUNE_POLICY_FIXED
        assert not default_agent.context_compressor.would_proactively_prune(50_000)

        ls_agent = _build({"proactive_prune_policy": "lazysweep"})
        assert ls_agent.context_compressor.proactive_prune_policy == PROACTIVE_PRUNE_POLICY_LAZYSWEEP
        assert ls_agent.context_compressor.would_proactively_prune(50_000)

    def test_turn_usage_feeds_cached_tokens_into_lazysweep_state(self):
        compressor = _make_compressor(policy=PROACTIVE_PRUNE_POLICY_LAZYSWEEP)
        agent = SimpleNamespace(
            context_compressor=compressor,
            model="test-model",
            provider="custom",
            base_url="http://127.0.0.1:8080/v1",
            api_mode="chat_completions",
            api_key="",
            session_id=None,
            _session_db=None,
            _session_db_created=False,
            session_api_calls=0,
            session_prompt_tokens=0,
            session_completion_tokens=0,
            session_total_tokens=0,
            session_input_tokens=0,
            session_output_tokens=0,
            session_cache_read_tokens=0,
            session_cache_write_tokens=0,
            session_reasoning_tokens=0,
            session_estimated_cost_usd=0.0,
            session_cost_status="unknown",
            session_cost_source="none",
            quiet_mode=True,
            verbose_logging=False,
            log_prefix="",
            client=None,
            _turn_route_task="",
            _usage_anchor=None,
            _current_response_anchor=None,
            _last_turn_usage=None,
            _last_prompt_size_tokens=0,
            _vprint=lambda *_a, **_kw: None,
            _safe_print=lambda *_a, **_kw: None,
        )
        msgs = [{"role": "user", "content": "hi"}]
        r1 = SimpleNamespace(
            id="resp-1",
            usage=SimpleNamespace(
                prompt_tokens=10_000,
                completion_tokens=200,
                total_tokens=10_200,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            ),
        )
        r2 = SimpleNamespace(
            id="resp-2",
            usage=SimpleNamespace(
                prompt_tokens=12_000,
                completion_tokens=300,
                total_tokens=12_300,
                prompt_tokens_details=SimpleNamespace(cached_tokens=5_000),
            ),
        )
        record_response_usage(agent, r1, messages=msgs, api_call_count=1, api_duration=0.1, compression_attempts=0, max_compression_attempts=3)
        record_response_usage(agent, r2, messages=msgs, api_call_count=2, api_duration=0.1, compression_attempts=0, max_compression_attempts=3)
        state = compressor._lazysweep()
        assert state.eviction_observations == 1
        # Turn 2 expected 10_000 cached, saw 5_000 -> instant_q=0.5 -> EWMA 0.3 * 0.5 = 0.15.
        assert state.eviction_q == pytest.approx(0.15)
        assert state.mean_output_tokens == pytest.approx(250.0)


class TestLazySweepProperties:
    @settings(max_examples=40, deadline=None)
    @given(
        live_tokens=st.lists(st.integers(min_value=1, max_value=4_000), min_size=3, max_size=20),
        dead_offsets=st.lists(st.integers(min_value=1, max_value=4_000), min_size=1, max_size=10),
        q=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        steps=st.integers(min_value=1, max_value=5),
    )
    def test_rent_monotonicity_and_cut_index_bounds(self, live_tokens, dead_offsets, q, steps):
        n = len(live_tokens)
        dead_indices = sorted({i % n for i in range(len(dead_offsets))})
        dead = [
            PrunableSegment(
                index=idx,
                key=f"seg:{idx}",
                full_tokens=live_tokens[idx] + dead_offsets[pos % len(dead_offsets)],
                stub_tokens=live_tokens[idx],
            )
            for pos, idx in enumerate(dead_indices)
        ]
        state = LazySweepState()
        prev_rents = {s.key: 0.0 for s in dead}
        total_live = sum(live_tokens)

        for _ in range(steps):
            decision = state.select_cut_index(live_tokens, dead, uncached_tokens=256, eviction_q=q)
            if decision.should_sweep:
                assert decision.cut_index is not None
                assert 0 <= decision.cut_index < n
                assert decision.cut_index in dead_indices
                assert decision.cumulative_rent >= decision.buy_cost - 1e-9
                assert decision.prefix_before_cut + decision.retained_after_cut == total_live
                assert decision.swept_keys
            state.accumulate_rent(dead, uncached_tokens=256, total_live_tokens=total_live, eviction_q=q)
            for s in dead:
                assert state.rent_for(s.key) >= prev_rents[s.key]
                prev_rents[s.key] = state.rent_for(s.key)

    @settings(max_examples=40, deadline=None)
    @given(
        retained=st.integers(min_value=1, max_value=100_000),
        prefix=st.integers(min_value=0, max_value=100_000),
        q1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        q2=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    )
    def test_corollary_1_monotonicity_in_q(self, retained, prefix, q1, q2):
        lo, hi = (q1, q2) if q1 <= q2 else (q2, q1)
        model = LazySweepCostModel()
        assert model.sweep_price(retained, prefix, eviction_q=hi) <= model.sweep_price(retained, prefix, eviction_q=lo) + 1e-12
        assert model.rent_rate(512, 256.0, eviction_q=hi, ctx_tokens=retained + prefix) >= (
            model.rent_rate(512, 256.0, eviction_q=lo, ctx_tokens=retained + prefix) - 1e-12
        )

    @settings(max_examples=30, deadline=None)
    @given(
        kappa=st.floats(min_value=2.0, max_value=25.0, allow_nan=False, allow_infinity=False),
        dead_sizes=st.lists(st.integers(min_value=200, max_value=3_000), min_size=4, max_size=14),
        live_per_step=st.integers(min_value=100, max_value=600),
    )
    def test_linear_full_sweep_competitive_ratio_vs_offline_opt(self, kappa, dead_sizes, live_per_step):
        """Theorem 2 invariant: online LazySweep Waste (Rent+Price) stays within deterministic bound vs OPT."""
        horizon = len(dead_sizes)
        stub = 20
        # At each call t, one tool segment arrives and dies immediately at call t (worst-case ski-rental test).
        model = LazySweepCostModel(linear_kappa=kappa)
        state = LazySweepState(cost_model=model)

        live_segs: list[int] = []
        unswept: list[PrunableSegment] = []
        ls_waste = 0.0
        w_minus_r = kappa - 1.0

        for t, d_tok in enumerate(dead_sizes):
            live_segs.append(stub)
            unswept.append(PrunableSegment(index=len(live_segs) - 1, key=f"t:{t}", full_tokens=d_tok, stub_tokens=stub))
            live_segs.append(live_per_step)

            decision = state.select_cut_index(live_segs, unswept, full_sweep_only=True)
            if decision.should_sweep and decision.cut_index is not None:
                ls_waste += decision.buy_cost
                state.record_sweep(decision.cut_index, decision.swept_keys)
                swept_set = set(decision.swept_keys)
                unswept = [s for s in unswept if s.key not in swept_set]
            ls_waste += sum(s.reclaimable_tokens for s in unswept)
            state.accumulate_rent(unswept, total_live_tokens=sum(live_segs))

        # Exact O(T^2) offline DP for full-sweep Rent+Price on this exact sequence.
        reclaim = [d - stub for d in dead_sizes]
        dp = [0.0] * (horizon + 1)
        for p in range(horizon - 1, -2, -1):
            cum_rent = 0.0
            active_g = 0
            best = float("inf")
            for t in range(p + 1, horizon):
                active_g += reclaim[t]
                # Sweep at call t clears all dead in (p, t]; earliest cut is index 2*(p+1).
                retained = (t - p) * (stub + live_per_step)
                buy = w_minus_r * retained
                cand = cum_rent + buy + dp[t + 1]
                best = min(best, cand)
                cum_rent += active_g
            dp[p + 1] = min(best, cum_rent)

        opt_waste = dp[0]
        # Theorem 2: 2(1 + eta)-competitive where eta accounts for discrete single-turn rent overshoot.
        assert ls_waste <= 2.5 * opt_waste + sum(reclaim) + 1e-6


class TestLazySweepE2E:
    def test_sqlite_in_place_rewrite_and_archive_preservation(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        db = open_persistence(profile_scope(home=tmp_path), eager=True)
        try:
            db.sessions.create(NewSession(session_id="ls-e2e-session", source="cli"))
            msgs = _transcript(n=8, chars=12_000)
            db.messages.append_batch("ls-e2e-session", [NewMessage.from_live(m) for m in msgs])
            stored = [
                m.as_openai_message()
                for m in db.messages.read_conversation(
                    "ls-e2e-session", ConversationRequest(include_row_ids=True)
                )
            ]
            for m in stored:
                m[_DB_PERSISTED_MARKER] = True
            original_row_ids = [m["_row_id"] for m in stored]

            # Fixed default with proactive_prune_tokens=0 must remain a strict no-op.
            fixed = _make_compressor(db=db, policy=PROACTIVE_PRUNE_POLICY_FIXED, proactive_prune_tokens=0)
            fixed_out, fixed_count = fixed.prune_tool_results_only(stored, current_tokens=50_000)
            assert fixed_out is stored and fixed_count == 0
            assert not (tmp_path / "cache" / "pruned").exists()

            # Opt-in LazySweep_q defers until accumulated rent covers buy cost, then commits in-place.
            ls = _make_compressor(db=db, policy=PROACTIVE_PRUNE_POLICY_LAZYSWEEP, proactive_prune_tokens=0)
            # First turn at q=0: rent is below re-prefill buy cost -> deferred no-op returning input object.
            out_turn1, count_turn1 = ls.prune_tool_results_only(stored, current_tokens=50_000)
            assert out_turn1 is stored and count_turn1 == 0
            assert not (tmp_path / "cache" / "pruned").exists()
            assert any(ls._lazysweep().rent_for(f"tc:call_{i}") > 0.0 for i in range(6))

            # Advance turns until break-even sweep commits.
            committed_msgs = stored
            committed_count = 0
            for _ in range(120):
                committed_msgs, committed_count = ls.prune_tool_results_only(stored, current_tokens=50_000)
                if committed_count > 0:
                    break

            assert committed_count > 0 and committed_msgs is not stored
            assert ls._lazysweep().sweep_count == 1

            # Verify every shortened row was archived byte-exact and SQLite was updated in place.
            changed = [(o, n) for o, n in zip(stored, committed_msgs) if o["content"] != n["content"]]
            assert len(changed) == committed_count
            for original, stub in changed:
                archive = _archive_path(stub["content"])
                assert archive.parent == tmp_path / "cache" / "pruned"
                assert archive.read_bytes() == original["content"].encode("utf-8")

            reloaded = [
                m.as_openai_message()
                for m in db.messages.read_conversation("ls-e2e-session", ConversationRequest(include_row_ids=True))
            ]
            assert len(reloaded) == len(stored)
            assert [m["_row_id"] for m in reloaded] == original_row_ids
            assert [m["content"] for m in reloaded] == [m["content"] for m in committed_msgs]
        finally:
            db.close()

    def test_fixed_policy_regression_parity_with_proactive_prune_tokens(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        msgs = _transcript(n=8, chars=12_000)
        fixed = _make_compressor(
            policy=PROACTIVE_PRUNE_POLICY_FIXED,
            proactive_prune_tokens=1_000,
            proactive_prune_min_result_chars=1_000,
            proactive_prune_min_reclaim_tokens=1_000,
        )
        pruned, count = fixed.prune_tool_results_only(msgs, current_tokens=100_000)
        assert count > 0 and pruned is not msgs
        assert fixed._proactive_prune_rearm_tokens > 0
        assert fixed._lazysweep_state is None
