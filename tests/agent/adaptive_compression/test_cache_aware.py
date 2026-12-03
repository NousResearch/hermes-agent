"""Cache-aware extensions: uncached prefill telemetry, separate prefill/decode judgement, hysteresis,
cache-miss and token guards, stable prefix selection, the shared-backend resource manager, metrics."""

from __future__ import annotations

import threading
import time

import pytest

from agent.adaptive_compression import AdaptiveCompressionController, InferenceSample, parse_adaptive_config
from agent.adaptive_compression.baseline import BaselineRegistry
from agent.adaptive_compression.cache_policy import aligned_prefix_tokens, stable_prefix_message_count
from agent.adaptive_compression.config import AdaptiveCompressionConfig
from agent.adaptive_compression.metrics import METRICS, AdaptiveMetrics
from agent.adaptive_compression.resources import ResourceManager
from agent.adaptive_compression.telemetry import build_sample, uncached_prefill

ROUTE = ("custom", "local-model", "127.0.0.1:11434")


# ── telemetry ────────────────────────────────────────────────────────────


def _build(prompt, cached, timings):
    return build_sample(provider="custom", model="m", backend="127.0.0.1:11434", prompt_tokens=prompt,
                        output_tokens=200, cached_tokens=cached, timings=timings, started_at=1000.0,
                        duration=30.0, first_chunk_at=1020.0)


def test_ollama_prompt_n_includes_cache_and_is_corrected():
    # Measured on Ollama 0.40.19 MLX: prompt_n is the whole prompt, prompt_ms only the uncached rest.
    s = _build(110_056, 102_400, {"prompt_n": 110_056, "prompt_ms": 14_044, "predicted_n": 64, "predicted_ms": 2_400})
    assert s.prefill_tokens == 110_056 - 102_400
    assert s.prefill_seconds == pytest.approx(14.044)
    assert s.prefill_tps == pytest.approx(7_656 / 14.044)
    assert s.cache_hit_ratio == pytest.approx(102_400 / 110_056)
    assert not s.cache_miss


def test_llama_cpp_prompt_n_already_excludes_cache():
    timings = {"prompt_n": 4_000, "prompt_ms": 2_000, "cache_n": 96_000, "predicted_n": 64, "predicted_ms": 2_000}
    assert uncached_prefill(timings, 100_000, 96_000) == (4_000, 2.0)


def test_full_cache_hit_has_no_prefill_rate_and_cold_prompt_is_a_miss():
    hit = _build(100_000, 99_900, {"prompt_n": 100_000, "prompt_ms": 80, "predicted_n": 64, "predicted_ms": 2_000})
    assert hit.prefill_tokens == 100 and hit.prefill_tps is None
    cold = _build(128_115, 0, {"prompt_n": 128_115, "prompt_ms": 168_277, "predicted_n": 64, "predicted_ms": 2_700})
    assert cold.cache_miss and cold.prefill_tps == pytest.approx(128_115 / 168.277)


# ── controller ───────────────────────────────────────────────────────────


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Harness:
    def __init__(self, **cfg):
        base = dict(enabled=True, baseline_min_samples=3, cooldown_seconds=60)
        base.update(cfg)
        self.clock = Clock()
        self.ctrl = AdaptiveCompressionController(AdaptiveCompressionConfig(**base), registry=BaselineRegistry(),
                                                  clock=self.clock)
        self.t, self.count = 0.0, 0

    def call(self, context, *, tps=25.0, output=400, prefill_tokens=0, prefill_s=None, cached=None):
        start, self.t = self.t, self.t + 31
        self.ctrl.bind(route=ROUTE, session_id="s1", compression_count=self.count)
        cached = context - prefill_tokens if cached is None else cached
        prefill_tps = prefill_tokens / prefill_s if prefill_s and prefill_tokens >= 256 else None
        sample = InferenceSample(
            provider=ROUTE[0], model=ROUTE[1], backend=ROUTE[2], context_tokens=context, output_tokens=output,
            cached_tokens=cached, started_at=start, ended_at=start + 30, source="provider", decode_tps=tps,
            prefill_tps=prefill_tps, reliable=True, prefill_tokens=prefill_tokens, prefill_seconds=prefill_s,
            cache_hit_ratio=cached / context if context else None,
        )
        self.ctrl.observe(sample, is_local=True)
        self.clock.now += 31

    def events(self, name):
        return [e for e in self.ctrl.events if e["event"] == name]


def test_prefill_judged_separately_from_decode():
    h = Harness(prefill_evaluation=True, min_prefill_tokens_per_second=300, min_prefill_tokens=8192)
    for _ in range(3):  # decode healthy, uncached prefill 200 t/s; short replies still judge prefill
        h.call(120_000, tps=30.0, output=20, prefill_tokens=20_000, prefill_s=100.0)
    req = h.events("requested")[0]
    assert req["reason"] == "sustained_prefill_degradation" and req["signal"] == "prefill"
    assert h.ctrl.pending_signal == "prefill" and h.ctrl.due(120_000)
    assert "prefill 200 t/s" in h.ctrl.describe_pending()


def test_prefill_off_by_default_and_small_prefills_not_judged():
    off = Harness()
    for _ in range(4):
        off.call(120_000, prefill_tokens=20_000, prefill_s=100.0)
    assert not off.ctrl.pending
    on = Harness(prefill_evaluation=True, min_prefill_tokens=8192)
    for _ in range(4):  # warm cache: only 2K new tokens per turn -> nothing to judge
        on.call(120_000, prefill_tokens=2_000, prefill_s=10.0)
    assert not on.ctrl.pending


def test_prefill_time_budget():
    h = Harness(prefill_evaluation=True, min_prefill_tokens_per_second=100, max_prefill_seconds=60)
    for _ in range(3):
        h.call(150_000, prefill_tokens=40_000, prefill_s=80.0)  # 500 t/s but 80 s per request
    assert h.events("requested")[0]["reason"] == "sustained_prefill_degradation"


def test_hysteresis_holds_streak_inside_recovery_band():
    h = Harness(min_tokens_per_second=8.0, recovery_hysteresis=1.25, threshold_mode="absolute")
    h.call(100_000, tps=7.0)
    h.call(100_000, tps=9.0)  # above the floor but inside 8*1.25=10: holds, does not reset
    h.call(100_000, tps=7.0)
    h.call(100_000, tps=7.5)
    assert h.events("requested") and h.events("degradation_held")
    plain = Harness(min_tokens_per_second=8.0, threshold_mode="absolute")
    for tps in (7.0, 9.0, 7.0, 7.5):
        plain.call(100_000, tps=tps)
    assert not plain.events("requested")  # old behaviour: 9.0 resets the streak


def test_repeated_cache_misses_request_cache_aware_compaction():
    h = Harness(cache_aware=True, min_prefill_tokens=8192)
    h.call(130_000, prefill_tokens=130_000, prefill_s=170.0, cached=0)
    assert not h.ctrl.pending
    h.call(130_000, prefill_tokens=130_000, prefill_s=170.0, cached=0)
    assert h.events("requested")[0]["reason"] == "repeated_cache_misses"
    h2 = Harness(cache_aware=True)
    h2.call(130_000, prefill_tokens=130_000, prefill_s=170.0, cached=0)
    h2.call(136_000, prefill_tokens=7_000, prefill_s=14.0)  # warm hit in between resets the streak
    h2.call(140_000, prefill_tokens=140_000, prefill_s=180.0, cached=0)
    assert not h2.ctrl.pending


def test_token_guard_ignores_cooldown_but_not_growth_guard():
    h = Harness(force_at_context_tokens=110_000, min_context_growth_since_compression=16_384)
    h.call(100_000)
    assert not h.ctrl.pending
    h.call(112_000)
    assert h.events("requested")[0]["reason"] == "context_token_limit" and h.ctrl.due(112_000)
    h.ctrl.finish(committed=True, tokens_before=112_000, compression_count=1)
    h.count = 1
    h.call(70_000)
    h.call(80_000)
    h.call(90_000)  # effectiveness judged (2 long samples after the skipped first)
    h.call(111_000)  # grown 41K since the compaction -> the guard fires again
    assert h.ctrl.pending


def test_session_budget_requests_compaction():
    h = Harness()
    h.ctrl.session_budget = 90_000
    h.call(95_000)
    req = h.events("requested")[0]
    assert req["reason"] == "session_token_budget" and req["signal"] == "budget"
    assert "shared session budget" in h.ctrl.describe_pending()


def test_metrics_low_cardinality():
    m = AdaptiveMetrics()
    for i in range(50):
        m.count_event("requested", f"Session-{i}/x", "decode")  # unsafe label values fold into "other"
    m.observe("decode_tps", 12.0)
    snap = m.snapshot()
    assert len(snap["counters"]) == 1 and snap["counters"][0]["reason"] == "other"
    assert "hermes_adaptive_compression_events_total" in m.render_prometheus()
    METRICS.reset()
    h = Harness(force_at_context_tokens=100_000)
    h.call(120_000)
    assert any(c["event"] == "requested" and c["reason"] == "context_token_limit"
               for c in METRICS.snapshot()["counters"])


def test_new_keys_parse_and_reject_bad_values():
    cfg, warnings = parse_adaptive_config({"enabled": True, "prefill_evaluation": True, "recovery_hysteresis": 5,
                                          "min_prefill_tokens": 10, "stable_prefix_tokens": 16384})
    assert cfg.prefill_evaluation and cfg.stable_prefix_tokens == 16384
    assert cfg.recovery_hysteresis == 1.0 and cfg.min_prefill_tokens == 8192
    assert len(warnings) == 2


# ── cache policy ─────────────────────────────────────────────────────────


def _est(msgs):
    return sum(len(m.get("content") or "") for m in msgs)


def test_stable_prefix_aligned_capped_and_tool_pair_safe():
    assert aligned_prefix_tokens(20_000, 8192) == 16_384
    msgs = [{"role": "system", "content": "s" * 4000}, {"role": "user", "content": "u" * 4000},
            {"role": "assistant", "content": "a" * 4000, "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": "t" * 4000}, {"role": "assistant", "content": "x" * 4000}]
    msgs += [{"role": "user", "content": "y" * 4000}] * 20
    # target 16384 -> 4 messages fit and the cut after the tool result is clean
    assert stable_prefix_message_count(msgs, 16_384, 8192, _est) == 4
    assert stable_prefix_message_count(msgs, 13_000, 8192, _est) == 2  # 8192 -> 2 msgs
    assert stable_prefix_message_count(msgs, 12_500, 4096, _est) == 2  # 12288 -> 3, cut before tool call
    assert stable_prefix_message_count(msgs[:5], 16_384, 8192, _est) == 1  # 25% of 20K = 5K cap
    stop = lambda m: m.get("role") == "assistant"
    assert stable_prefix_message_count(msgs, 16_384, 8192, _est, stop_at=stop) == 2


def test_window_mixin_honours_stable_prefix_hint():
    from agent.context_compressor_window import CompactionWindowMixin

    class W(CompactionWindowMixin):
        pin_task_turn, compression_count, _previous_summary, protect_first_n = False, 1, None, 3

    w = W()
    msgs = [{"role": "system", "content": "s"}] + [{"role": "user", "content": "u"}] * 10
    assert w._protect_head_size(msgs) == 1  # decayed after the first compaction
    w.stable_prefix_messages = 4
    assert w._protect_head_size(msgs) == 4
    w.stable_prefix_messages = 0
    assert w._protect_head_size(msgs) == 1


# ── resource manager ─────────────────────────────────────────────────────


def test_session_budget_shares_only_under_contention(tmp_path):
    rm = ResourceManager(tmp_path)
    rm.heartbeat("127.0.0.1:11434", "a", 100_000)
    rm.heartbeat("127.0.0.1:11434", "b", 50_000)
    assert set(rm.active_sessions("127.0.0.1:11434", 900)) == {"a", "b"}
    kw = dict(global_budget=200_000, session_budget=0, idle_seconds=900)
    assert rm.session_budget("127.0.0.1:11434", "a", share=True, **kw) == 100_000
    assert rm.session_budget("127.0.0.1:11434", "a", share=False, **kw) == 200_000
    assert rm.session_budget("127.0.0.1:11434", "a", global_budget=0, session_budget=0, idle_seconds=900) is None
    assert rm.session_budget("127.0.0.1:11434", "a", global_budget=0, session_budget=80_000, idle_seconds=900) == 80_000


def test_prefill_lock_is_exclusive_bounded_and_marks_contention(tmp_path):
    a, b = ResourceManager(tmp_path), ResourceManager(tmp_path)
    slot = a.acquire_prefill("h:1", timeout=1)
    assert slot.acquired and not a.contended("h:1")
    t0 = time.monotonic()
    skipped = b.acquire_prefill("h:1", timeout=0.6)
    assert not skipped.acquired and time.monotonic() - t0 >= 0.5 and b.contended("h:1")
    got = {}
    th = threading.Thread(target=lambda: got.setdefault("s", b.acquire_prefill("h:1", timeout=5)))
    th.start()
    time.sleep(0.4)
    slot.release()
    slot.release()  # idempotent
    th.join(5)
    assert got["s"].acquired and got["s"].waited >= 0.25
    got["s"].release()
    free = b.acquire_prefill("h:1", timeout=5, interrupted=lambda: True)  # free lock: taken at once
    assert free.acquired
    free.release()


def test_hooks_prefill_slot_noop_when_disabled():
    from types import SimpleNamespace

    from agent.adaptive_compression import acquire_prefill_slot

    slot = acquire_prefill_slot(SimpleNamespace(adaptive_compression=None))
    assert not slot.acquired
    slot.release()
