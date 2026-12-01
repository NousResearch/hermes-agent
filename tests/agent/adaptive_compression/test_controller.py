"""Decision behaviour of the adaptive controller, driven by synthetic samples and a fake clock."""

from __future__ import annotations

import pytest

from agent.adaptive_compression import AdaptiveCompressionConfig, AdaptiveCompressionController, InferenceSample
from agent.adaptive_compression.baseline import BaselineRegistry

ROUTE = ("custom", "local-model", "127.0.0.1:11434")


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _config(**kw):
    base = dict(enabled=True, min_context_tokens=65_536, min_tokens_per_second=8.0, relative_speed_threshold=0.35,
                threshold_mode="combined", consecutive_slow_samples=3, min_generated_tokens=128,
                baseline_min_samples=3, cooldown_seconds=300, min_context_growth_since_compression=16_384,
                min_speed_improvement_ratio=1.2, max_ineffective_attempts=2)
    base.update(kw)
    return AdaptiveCompressionConfig(**base)


class Harness:
    def __init__(self, registry=None, **cfg):
        self.clock = Clock()
        self.registry = registry or BaselineRegistry()
        self.ctrl = AdaptiveCompressionController(_config(**cfg), registry=self.registry, clock=self.clock)
        self.count = 0
        self.route = ROUTE
        self.t = 0.0

    def call(self, context, tps, *, output=400, start=None, duration=10.0, local=True, interrupted=False,
             reliable=True):
        start = self.t if start is None else start
        self.t = start + duration + 1
        self.ctrl.bind(route=self.route, session_id="s1", compression_count=self.count)
        sample = InferenceSample(
            provider=self.route[0], model=self.route[1], backend=self.route[2], context_tokens=context,
            output_tokens=output, cached_tokens=0, started_at=start, ended_at=start + duration,
            source="provider" if reliable else "none", decode_tps=tps if reliable else None, reliable=reliable,
            unreliable_reason="" if reliable else "no_usage",
        )
        self.ctrl.observe(sample, is_local=local, interrupted=interrupted)
        self.clock.now += duration + 1

    def warm_baseline(self, tps=25.0, n=4, context=8_000):
        for _ in range(n):  # the first sample is warm-up and is not learned
            self.call(context, tps)

    def events(self, name):
        return [e for e in self.ctrl.events if e["event"] == name]


def test_healthy_large_context_never_requests_compression():
    h = Harness()
    h.warm_baseline()
    for _ in range(10):
        h.call(200_000, 22.0)
    assert not h.ctrl.pending
    assert h.ctrl.due(200_000) is False


def test_sustained_degradation_requests_then_gate_starts():
    h = Harness()
    h.warm_baseline()
    for _ in range(3):
        h.call(143_800, 1.2)
    assert h.ctrl.pending
    assert h.events("requested")[0]["reason"] == "sustained_decode_degradation"
    assert h.ctrl.due(143_800) is True
    assert h.events("started")


def test_temporary_degradation_is_forgiven():
    h = Harness()
    h.warm_baseline()
    h.call(143_800, 1.2)
    h.call(143_800, 1.2)
    h.call(143_800, 24.0)  # recovers: streak resets
    h.call(143_800, 1.2)
    h.call(143_800, 1.2)
    assert not h.ctrl.pending


def test_low_throughput_at_small_context_is_not_a_context_problem():
    h = Harness()
    for _ in range(10):
        h.call(20_000, 1.0)
    assert not h.ctrl.pending
    assert h.registry.snapshot(ROUTE) == (None, 0)  # below the absolute floor: never learned as healthy


def test_short_responses_neither_count_nor_reset():
    h = Harness()
    h.warm_baseline()
    h.call(143_800, 1.0)
    h.call(143_800, 30.0, output=20)  # too short to judge, even though it looks fast
    h.call(143_800, 1.0)
    h.call(143_800, 1.0)
    assert h.ctrl.pending


def test_absolute_mode_fires_without_baseline():
    h = Harness(threshold_mode="absolute")
    for _ in range(3):
        h.call(143_800, 5.0)
    assert h.ctrl.pending


def test_relative_mode_requires_confident_baseline():
    h = Harness(threshold_mode="relative")
    for _ in range(3):
        h.call(143_800, 5.0)
    assert not h.ctrl.pending  # no baseline yet
    h.warm_baseline(tps=40.0)
    for _ in range(3):
        h.call(143_800, 12.0)  # above the absolute floor but < 35% of 40
    assert h.ctrl.pending


def test_combined_mode_needs_absolute_and_relative_once_baseline_is_confident():
    h = Harness()
    h.warm_baseline(tps=9.0)  # a slow machine: healthy is 9 t/s
    for _ in range(4):
        h.call(143_800, 7.0)  # below 8 t/s absolute floor, but 78% of baseline
    assert not h.ctrl.pending
    for _ in range(3):
        h.call(143_800, 2.0)
    assert h.ctrl.pending


def test_combined_mode_without_baseline_uses_absolute_floor():
    h = Harness()
    for _ in range(3):
        h.call(143_800, 2.0)
    assert h.ctrl.pending


def test_insufficient_baseline_samples_do_not_enable_relative_check():
    h = Harness(threshold_mode="relative", baseline_min_samples=5)
    h.warm_baseline(tps=40.0, n=3)  # only 2 learned
    for _ in range(3):
        h.call(143_800, 10.0)
    assert not h.ctrl.pending


def test_baseline_rejects_degraded_outliers():
    h = Harness()
    h.warm_baseline(tps=25.0, n=6)
    median_before, n_before = h.registry.snapshot(ROUTE)
    for _ in range(5):
        h.call(8_000, 9.0)  # healthy-context but suspiciously slow: below half the median
    assert h.registry.snapshot(ROUTE) == (median_before, n_before)
    assert h.registry._baselines[ROUTE].rejected == 5


def test_degraded_large_context_samples_never_enter_baseline():
    h = Harness()
    h.warm_baseline(tps=25.0)
    _, n_before = h.registry.snapshot(ROUTE)
    for _ in range(5):
        h.call(150_000, 1.0)
    assert h.registry.snapshot(ROUTE)[1] == n_before


def test_first_sample_after_route_change_is_warmup_and_route_change_invalidates():
    h = Harness()
    h.warm_baseline(tps=25.0)
    h.call(143_800, 1.0)
    h.call(143_800, 1.0)
    h.route = ("custom", "other-model", "127.0.0.1:11434")
    h.call(8_000, 30.0)  # warm-up sample for the new route is not learned
    assert h.events("baseline_invalidated")[0]["model"] == "other-model"
    assert h.registry.snapshot(h.route) == (None, 0)
    h.call(8_000, 30.0)
    assert h.registry.snapshot(h.route) == (30.0, 1)
    h.call(143_800, 1.0)
    assert not h.ctrl.pending  # the old model's streak did not carry over


def test_cloud_route_is_ignored_when_local_only():
    h = Harness()
    for _ in range(5):
        h.call(143_800, 1.0, local=False)
    assert not h.ctrl.pending
    assert h.events("skipped")[0]["reason"] == "not_local"


def test_unreliable_and_interrupted_samples_are_skipped():
    h = Harness()
    for _ in range(5):
        h.call(143_800, 1.0, reliable=False)
        h.call(143_800, 1.0, interrupted=True)
    assert not h.ctrl.pending
    assert len(h.events("telemetry_unavailable")) == 1  # reported once, not per call


def test_concurrent_requests_on_shared_backend_are_not_evidence():
    registry = BaselineRegistry()
    a, b = Harness(registry), Harness(registry)
    a.warm_baseline()
    for i in range(4):
        start = 1000.0 + i * 20
        b.call(143_800, 2.0, start=start, duration=10)
        a.call(143_800, 2.0, start=start + 1, duration=10)  # overlaps b's request
    assert not a.ctrl.pending
    assert a.events("concurrent_inference")


def test_cooldown_and_context_growth_after_adaptive_compression():
    h = Harness()
    h.warm_baseline()
    for _ in range(3):
        h.call(143_800, 1.0)
    assert h.ctrl.due(143_800)
    h.ctrl.finish(committed=True, tokens_before=143_800, compression_count=1)
    h.count = 1
    for _ in range(3):  # skipped cold call + 2 judged calls, still degraded
        h.call(80_000, 1.0)
    assert h.events("effectiveness")[-1]["status"] == "no_improvement"
    for _ in range(3):
        h.call(85_000, 1.0)
    assert h.events("skipped")[-1]["reason"] in {"cooldown", "insufficient_context_growth"}
    h.clock.now += 400
    for _ in range(3):
        h.call(85_000, 1.0)
    assert h.events("skipped")[-1]["reason"] == "insufficient_context_growth"
    for _ in range(3):
        h.call(100_000, 1.0)
    assert h.ctrl.pending


def test_effective_compression_resets_ineffective_count():
    h = Harness()
    h.warm_baseline()
    for _ in range(3):
        h.call(143_800, 1.0)
    h.ctrl.due(143_800)
    h.ctrl.finish(committed=True, tokens_before=143_800, compression_count=1)
    h.count = 1
    h.call(80_000, 3.0)  # cold-cache call, skipped
    h.call(80_000, 21.0)
    h.call(80_000, 22.0)
    ev = h.events("effectiveness")[-1]
    assert ev["status"] == "performance_recovered" and ev["tokens_after"] == 80_000
    assert ev["ratio"] == pytest.approx(21.5)


def test_repeated_ineffective_compression_opens_circuit_breaker():
    h = Harness(cooldown_seconds=0, min_context_growth_since_compression=0)
    h.warm_baseline()
    for attempt in range(2):
        for _ in range(3):
            h.call(143_800, 1.0)
        assert h.ctrl.due(143_800), attempt
        h.ctrl.finish(committed=True, tokens_before=143_800, compression_count=attempt + 1)
        h.count = attempt + 1
        for _ in range(3):
            h.call(140_000, 1.0)
    assert h.events("circuit_breaker_opened")
    for _ in range(3):
        h.call(150_000, 1.0)
    assert h.ctrl.due(150_000) is False
    assert h.ctrl.status()["state"] == "circuit_breaker_open"
    h.clock.now += 601
    for _ in range(3):
        h.call(150_000, 1.0)
    assert h.ctrl.due(150_000) is True  # breaker is temporary


def test_failed_compression_keeps_session_and_backs_off():
    h = Harness()
    h.warm_baseline()
    for _ in range(3):
        h.call(143_800, 1.0)
    assert h.ctrl.due(143_800)
    h.ctrl.finish(committed=False, tokens_before=143_800, compression_count=0)
    assert h.events("failed")
    for _ in range(3):
        h.call(143_800, 1.0)
    assert not h.ctrl.pending and h.events("skipped")[-1]["reason"] == "cooldown"


def test_static_compaction_elsewhere_starts_cooldown():
    h = Harness()
    h.warm_baseline()
    h.call(143_800, 1.0)
    h.count = 1  # the threshold trigger compacted between calls
    for _ in range(4):
        h.call(150_000, 1.0)
    assert not h.ctrl.pending
    assert h.events("cooldown_started")[0]["adaptive"] is False


def test_gate_drops_pending_request_when_context_shrank():
    h = Harness()
    h.warm_baseline()
    for _ in range(3):
        h.call(143_800, 1.0)
    assert h.ctrl.due(30_000) is False
    assert not h.ctrl.pending


def test_session_reset_clears_state():
    h = Harness()
    h.warm_baseline()
    h.call(143_800, 1.0)
    h.call(143_800, 1.0)
    h.ctrl.bind(route=ROUTE, session_id="s2", compression_count=0)
    h.ctrl.observe(InferenceSample(provider="custom", model="local-model", backend="127.0.0.1:11434",
                                   context_tokens=143_800, output_tokens=400, cached_tokens=0, started_at=0,
                                   ended_at=0, source="provider", decode_tps=1.0, reliable=True), is_local=True)
    assert not h.ctrl.pending
    assert h.events("session_reset")


def test_status_snapshot_is_content_free_numbers():
    h = Harness()
    h.warm_baseline()
    h.call(143_800, 1.2)
    status = h.ctrl.status()
    assert status["state"] == "monitoring"
    assert status["context_tokens"] == 143_800 and status["decode_tps"] == 1.2
    assert status["baseline_tps"] == 25.0 and status["performance_ratio"] == pytest.approx(1.2 / 25.0)
