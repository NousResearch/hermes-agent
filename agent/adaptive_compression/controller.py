"""Per-agent adaptive compression decisions.

Flow: :meth:`AdaptiveCompressionController.observe` runs after every completed model call with one
:class:`~agent.adaptive_compression.telemetry.InferenceSample`. Degraded samples at a large context
build a streak; a streak of ``consecutive_slow_samples`` records a PENDING request. Nothing is
interrupted: the post-tool gate asks :meth:`due` at the next safe boundary (all tool results appended,
no request in flight) and, when it says yes, runs the existing compressor with
``trigger="adaptive_performance"`` and reports back through :meth:`finish`. The next samples then
judge whether the compaction restored throughput; repeated ineffective compactions open a temporary
circuit breaker. Static threshold compaction and every existing breaker stay in charge of safety.

Signals are judged independently (each opt-in beyond decode): ``decode`` (generation speed),
``prefill`` (uncached prefill throughput or a per-request prefill time budget), ``cache`` (repeated
large cache misses: every request re-prefills the whole context, so a smaller context pays off at
once), and ``tokens`` / ``budget`` (a hard prompt-size guard and the shared-backend session budget
from :mod:`agent.adaptive_compression.resources`). A recovery band (``recovery_hysteresis``) keeps a
streak alive for samples just above a floor, so a backend hovering at the floor neither flaps nor
resets the streak on every other call.

All timing here uses ``time.monotonic``. Events are content-free structured log lines
(``adaptive_compression.<event> key=value ...``) on the ``agent.adaptive_compression`` logger and are
also kept in a short in-memory ring for status displays and tests.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional

from agent.adaptive_compression.baseline import REGISTRY, BaselineRegistry, RouteKey
from agent.adaptive_compression.config import AdaptiveCompressionConfig
from agent.adaptive_compression.metrics import METRICS
from agent.adaptive_compression.telemetry import InferenceSample

logger = logging.getLogger("agent.adaptive_compression")

ADAPTIVE_TRIGGER = "adaptive_performance"
# Samples judged per effectiveness verdict, after the first post-compaction call is skipped as the
# cold-cache re-prefill of the rewritten prompt.
_EFFECTIVENESS_SAMPLES = 2
_BREAKER_COOLDOWN_MULTIPLIER = 6
_MIN_BREAKER_SECONDS = 600.0
# Consecutive large cache misses before a cache-aware compaction is requested.
_CACHE_MISS_STREAK = 2


@dataclass
class _Compaction:
    """The last compaction this controller saw, for cooldown, growth and effectiveness."""

    at: float
    adaptive: bool
    tokens_before: int
    degraded_tps: Optional[float]
    tokens_after: Optional[int] = None
    skipped_first: bool = False
    after_samples: list[float] = field(default_factory=list)
    judged: bool = False


class AdaptiveCompressionController:
    """Sustained-degradation detector and adaptive-trigger state machine for one agent."""

    def __init__(
        self, config: AdaptiveCompressionConfig, *, registry: BaselineRegistry = REGISTRY,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._registry = registry
        self._clock = clock
        self.events: deque[dict[str, Any]] = deque(maxlen=64)
        self._route: Optional[RouteKey] = None
        self._session_id: Optional[str] = None
        self._seen_compression_count: Optional[int] = None
        self._reset_session_state()

    # ── state ────────────────────────────────────────────────────────────

    def _reset_session_state(self) -> None:
        self._slow_tps: list[float] = []
        self._slow_prefill: list[float] = []
        self._cache_miss_streak = 0
        self._pending_reason: Optional[str] = None
        self._pending_signal: Optional[str] = None
        self._pending_ignore_cooldown = False
        # Set by the hooks from the resource manager before each observe (None = no budget).
        self.session_budget: Optional[int] = None
        self._last_compaction: Optional[_Compaction] = None
        self._ineffective = 0
        self._breaker_until = 0.0
        self._warmup = True
        self._last_sample: Optional[InferenceSample] = None
        self._last_skip_reason: Optional[str] = None
        self._telemetry_gap_reported = False

    @property
    def pending(self) -> bool:
        return self._pending_reason is not None

    def _emit(self, event: str, level: int = logging.INFO, **fields: Any) -> None:
        record = {"event": event, **{k: v for k, v in fields.items() if v is not None}}
        self.events.append(record)
        METRICS.count_event(event, fields.get("reason"), fields.get("signal"))
        if logger.isEnabledFor(level):
            body = " ".join(f"{k}={_fmt(v)}" for k, v in record.items() if k != "event")
            logger.log(level, "adaptive_compression.%s %s", event, body)

    def _skip(self, reason: str, **fields: Any) -> None:
        # One line per distinct reason in a row: a breaker or cooldown would otherwise log every call.
        if reason != self._last_skip_reason:
            self._last_skip_reason = reason
            self._emit("skipped", reason=reason, **fields)

    # ── observation ──────────────────────────────────────────────────────

    def bind(self, *, route: RouteKey, session_id: Optional[str], compression_count: Optional[int]) -> None:
        """Track route/session identity and compactions done by any other trigger."""
        if self._route is not None and route != self._route:
            self._emit("baseline_invalidated", reason="model_or_backend_switch",
                       previous_model=self._route[1], model=route[1])
            self._reset_session_state()
        elif self._session_id is not None and session_id != self._session_id:
            self._emit("session_reset")
            self._reset_session_state()
        self._route, self._session_id = route, session_id
        if compression_count is not None:
            if self._seen_compression_count is not None and compression_count > self._seen_compression_count:
                last = self._last_sample
                self._start_compaction(adaptive=False, tokens_before=last.context_tokens if last else 0)
            self._seen_compression_count = compression_count

    def observe(self, sample: InferenceSample, *, is_local: bool, interrupted: bool = False) -> None:
        """Fold one completed call into the baseline, the streak and any running effectiveness check."""
        cfg = self.config
        if interrupted:
            self._emit("telemetry_unreliable", logging.DEBUG, reason="interrupted")
            return
        if not sample.reliable:
            if not self._telemetry_gap_reported:
                self._telemetry_gap_reported = True
                self._emit("telemetry_unavailable", reason=sample.unreliable_reason, provider=sample.provider,
                           model=sample.model)
            return
        concurrent = self._registry.record_window(sample.backend, sample.started_at, sample.ended_at, id(self))
        self._last_sample = sample
        if cfg.local_only and not is_local:
            self._skip("not_local", provider=sample.provider)
            return
        decode = float(sample.decode_tps or 0.0)
        long_enough = sample.output_tokens >= cfg.min_generated_tokens
        self._record_metrics(sample, long_enough)
        self._track_effectiveness(sample, decode, long_enough, concurrent)
        if concurrent:
            # Shared backend: a slow call says nothing about this context; neither learn nor count it.
            self._emit("concurrent_inference", logging.DEBUG, tps=decode, context=sample.context_tokens)
            return
        if sample.context_tokens >= cfg.min_context_tokens:
            self._guard_tokens(sample)
            if cfg.prefill_evaluation:
                self._judge_prefill(sample)
            if cfg.cache_aware:
                self._judge_cache(sample)
        if not long_enough:
            return
        warmup, self._warmup = self._warmup, False
        if sample.context_tokens < cfg.min_context_tokens:
            if not warmup and decode >= cfg.min_tokens_per_second:
                self._learn(decode, sample)
            self._slow_tps.clear()
            return
        self._judge_large_context(sample, decode)

    def _learn(self, decode: float, sample: InferenceSample) -> None:
        assert self._route is not None
        before, _ = self._registry.snapshot(self._route)
        kept, median, count = self._registry.offer(self._route, decode, self.config.baseline_min_samples)
        if not kept:
            self._emit("baseline_outlier_rejected", logging.DEBUG, tps=decode, baseline=median)
        elif before is None:
            self._emit("baseline_initialized", tps=decode, context=sample.context_tokens, model=sample.model)
        elif count == self.config.baseline_min_samples:
            self._emit("baseline_confident", baseline=median, samples=count)
        else:
            self._emit("baseline_updated", logging.DEBUG, baseline=median, samples=count)

    def _record_metrics(self, sample: InferenceSample, long_enough: bool) -> None:
        if long_enough:
            METRICS.observe("decode_tps", sample.decode_tps)
        METRICS.observe("prefill_tps", sample.prefill_tps)
        METRICS.observe("prefill_seconds", sample.prefill_seconds if sample.prefill_tokens else None)
        METRICS.observe("cache_hit_ratio", sample.cache_hit_ratio)

    def _is_degraded(self, decode: float, scale: float = 1.0) -> tuple[bool, Optional[float]]:
        """Degraded against the floors; ``scale`` > 1 widens them for the recovery band."""
        cfg = self.config
        assert self._route is not None
        median, count = self._registry.snapshot(self._route)
        baseline = median if median is not None and count >= cfg.baseline_min_samples else None
        absolute = decode < cfg.min_tokens_per_second * scale
        relative = baseline is not None and decode < cfg.relative_speed_threshold * baseline * scale
        if cfg.threshold_mode == "absolute":
            return absolute, baseline
        if cfg.threshold_mode == "relative":
            return relative, baseline
        return absolute and (relative or baseline is None), baseline

    def _judge_large_context(self, sample: InferenceSample, decode: float) -> None:
        cfg = self.config
        degraded, baseline = self._is_degraded(decode)
        if not degraded:
            if self._slow_tps and cfg.recovery_hysteresis > 1.0 and self._is_degraded(decode, cfg.recovery_hysteresis)[0]:
                self._emit("degradation_held", logging.DEBUG, signal="decode", tps=decode,
                           streak=len(self._slow_tps))
                return
            if self._slow_tps:
                self._emit("recovered", logging.DEBUG, signal="decode", tps=decode)
            self._slow_tps.clear()
            return
        self._slow_tps.append(decode)
        streak = len(self._slow_tps)
        self._emit("degradation_detected", signal="decode", tps=decode, baseline=baseline,
                   context=sample.context_tokens, streak=streak, needed=cfg.consecutive_slow_samples)
        if streak < cfg.consecutive_slow_samples:
            return
        self._request("sustained_decode_degradation", "decode", sample,
                      tps=statistics.median(self._slow_tps), baseline=baseline)

    def _judge_prefill(self, sample: InferenceSample) -> None:
        """Uncached prefill throughput and the per-request prefill budget (cache hits never count)."""
        cfg = self.config
        if sample.prefill_tokens < cfg.min_prefill_tokens or sample.prefill_seconds is None:
            return
        tps = sample.prefill_tps
        slow = tps is not None and tps < cfg.min_prefill_tokens_per_second
        over_budget = cfg.max_prefill_seconds > 0 and sample.prefill_seconds > cfg.max_prefill_seconds
        if not (slow or over_budget):
            held = (self._slow_prefill and cfg.recovery_hysteresis > 1.0 and tps is not None
                    and tps < cfg.min_prefill_tokens_per_second * cfg.recovery_hysteresis)
            if held:
                self._emit("degradation_held", logging.DEBUG, signal="prefill", prefill_tps=tps,
                           streak=len(self._slow_prefill))
            else:
                self._slow_prefill.clear()
            return
        self._slow_prefill.append(tps if tps is not None else 0.0)
        streak = len(self._slow_prefill)
        self._emit("degradation_detected", signal="prefill", prefill_tps=tps, prefill_s=sample.prefill_seconds,
                   prefill_tokens=sample.prefill_tokens, cache_ratio=sample.cache_hit_ratio,
                   context=sample.context_tokens, streak=streak, needed=cfg.consecutive_slow_samples)
        if streak >= cfg.consecutive_slow_samples:
            self._request("sustained_prefill_degradation", "prefill", sample,
                          prefill_tps=statistics.median(self._slow_prefill), prefill_s=sample.prefill_seconds)

    def _judge_cache(self, sample: InferenceSample) -> None:
        """Repeated large cache misses: each request re-prefills the whole context, so shrink it now."""
        if sample.cache_hit_ratio is None:
            return
        if not (sample.cache_miss and sample.prefill_tokens >= self.config.min_prefill_tokens):
            self._cache_miss_streak = 0
            return
        self._cache_miss_streak += 1
        self._emit("cache_miss", signal="cache", cache_ratio=sample.cache_hit_ratio,
                   prefill_tokens=sample.prefill_tokens, prefill_s=sample.prefill_seconds,
                   context=sample.context_tokens, streak=self._cache_miss_streak, needed=_CACHE_MISS_STREAK)
        if self._cache_miss_streak >= _CACHE_MISS_STREAK:
            self._request("repeated_cache_misses", "cache", sample, prefill_s=sample.prefill_seconds)

    def _guard_tokens(self, sample: InferenceSample) -> None:
        """Hard prompt-size guard and shared-backend session budget, independent of throughput."""
        cfg = self.config
        limits = []
        if cfg.force_at_context_tokens > 0:
            limits.append((cfg.force_at_context_tokens, "context_token_limit", "tokens"))
        if self.session_budget:
            limits.append((int(self.session_budget), "session_token_budget", "budget"))
        for limit, reason, signal in sorted(limits):
            if sample.context_tokens >= limit:
                self._request(reason, signal, sample, ignore_cooldown=True, limit=limit)
                return

    def _request(self, reason: str, signal: str, sample: InferenceSample, *, ignore_cooldown: bool = False,
                 **fields: Any) -> None:
        """Record a pending compaction request unless one is pending or a guard blocks it."""
        if self.pending:
            return
        block = self._block_reason(sample.context_tokens, ignore_cooldown=ignore_cooldown)
        if block:
            self._skip(block, context=sample.context_tokens, signal=signal)
            return
        self._pending_reason, self._pending_signal = reason, signal
        self._pending_ignore_cooldown = ignore_cooldown
        self._last_skip_reason = None
        self._emit("requested", reason=reason, signal=signal, context=sample.context_tokens,
                   cache_ratio=sample.cache_hit_ratio, **fields)

    # ── gate ─────────────────────────────────────────────────────────────

    def _block_reason(self, context_tokens: int, *, ignore_cooldown: bool = False) -> Optional[str]:
        cfg, now = self.config, self._clock()
        if now < self._breaker_until:
            return "circuit_breaker_open"
        last = self._last_compaction
        if last is not None:
            if not ignore_cooldown and now - last.at < cfg.cooldown_seconds:
                return "cooldown"
            grown = context_tokens - last.tokens_after if last.tokens_after is not None else None
            if grown is not None and grown < cfg.min_context_growth_since_compression:
                return "insufficient_context_growth"
            if last.adaptive and not last.judged:
                return "awaiting_effectiveness"
        return None

    def due(self, context_tokens: int) -> bool:
        """At a safe boundary: should the existing compressor run now for performance reasons?"""
        if not self.pending:
            return False
        if context_tokens < self.config.min_context_tokens:
            self._pending_reason = None
            self._skip("context_below_minimum", context=context_tokens)
            return False
        block = self._block_reason(context_tokens, ignore_cooldown=self._pending_ignore_cooldown)
        if block:
            self._pending_reason = None
            self._skip(block, context=context_tokens)
            return False
        self._emit("started", reason=self._pending_reason, signal=self._pending_signal, context=context_tokens,
                   tps=statistics.median(self._slow_tps) if self._slow_tps else None)
        return True

    @property
    def pending_signal(self) -> Optional[str]:
        return self._pending_signal if self.pending else None

    def describe_pending(self) -> str:
        """One status line for the surface printing the compaction notice (no content, numbers only)."""
        tps = statistics.median(self._slow_tps) if self._slow_tps else None
        baseline = self._registry.snapshot(self._route)[0] if self._route else None
        sample = self._last_sample
        if self._pending_signal == "prefill" and self._slow_prefill:
            return f"prefill {statistics.median(self._slow_prefill):.0f} t/s"
        if self._pending_signal == "cache":
            return "repeated prompt-cache misses" + (f", {sample.prefill_seconds:.0f}s prefill"
                                                     if sample and sample.prefill_seconds else "")
        if self._pending_signal in ("tokens", "budget"):
            return ("context size limit" if self._pending_signal == "tokens" else "shared session budget") + (
                f", {sample.context_tokens} tokens" if sample else "")
        parts = [f"decode {tps:.1f} t/s" if tps is not None else "decode throughput degraded"]
        if baseline:
            parts.append(f"baseline {baseline:.1f} t/s")
        return ", ".join(parts)

    def finish(self, *, committed: bool, tokens_before: int, compression_count: Optional[int]) -> None:
        """Report the outcome of the compaction :meth:`due` asked for."""
        if compression_count is not None:
            self._seen_compression_count = compression_count
        if committed:
            self._emit("completed", tokens_before=tokens_before)
            self._start_compaction(adaptive=True, tokens_before=tokens_before)
        else:
            # Lock-skip, breaker or summary failure: the session is untouched; back off like a compaction.
            self._emit("failed", logging.WARNING, reason="compressor_returned_unchanged", tokens_before=tokens_before)
            self._last_compaction = _Compaction(at=self._clock(), adaptive=True, tokens_before=tokens_before,
                                                degraded_tps=None, judged=True)
        self._pending_reason = None
        self._clear_streaks()

    def _clear_streaks(self) -> None:
        self._slow_tps.clear()
        self._slow_prefill.clear()
        self._cache_miss_streak = 0
        self._pending_ignore_cooldown = False

    def _start_compaction(self, *, adaptive: bool, tokens_before: int) -> None:
        degraded = statistics.median(self._slow_tps) if self._slow_tps else None
        # A threshold compaction with no degraded window has nothing to judge; it still starts the cooldown.
        self._last_compaction = _Compaction(at=self._clock(), adaptive=adaptive, tokens_before=tokens_before,
                                            degraded_tps=degraded, judged=degraded is None and not adaptive)
        self._pending_reason = None
        self._clear_streaks()
        self._emit("cooldown_started", seconds=self.config.cooldown_seconds, adaptive=adaptive)

    # ── effectiveness ────────────────────────────────────────────────────

    def _track_effectiveness(self, sample: InferenceSample, decode: float, long_enough: bool, concurrent: bool) -> None:
        last = self._last_compaction
        if last is None or last.judged:
            return
        if last.tokens_after is None:
            last.tokens_after = sample.context_tokens
        if not last.skipped_first:
            last.skipped_first = True  # cold-cache re-prefill of the rewritten prompt
            return
        if concurrent or not long_enough:
            return
        last.after_samples.append(decode)
        if len(last.after_samples) < _EFFECTIVENESS_SAMPLES:
            return
        last.judged = True
        after = statistics.median(last.after_samples)
        ratio = after / last.degraded_tps if last.degraded_tps else None
        effective = ratio is None or ratio >= self.config.min_speed_improvement_ratio
        self._emit("effectiveness", adaptive=last.adaptive, tokens_before=last.tokens_before,
                   tokens_after=last.tokens_after, tps_before=last.degraded_tps, tps_after=after, ratio=ratio,
                   status="performance_recovered" if effective else "no_improvement")
        if not last.adaptive:
            return
        if effective:
            self._ineffective = 0
            return
        self._ineffective += 1
        if self._ineffective >= self.config.max_ineffective_attempts:
            seconds = max(_MIN_BREAKER_SECONDS, _BREAKER_COOLDOWN_MULTIPLIER * self.config.cooldown_seconds)
            self._breaker_until = self._clock() + seconds
            self._ineffective = 0
            self._emit("circuit_breaker_opened", logging.WARNING, seconds=seconds,
                       reason="compaction_did_not_restore_throughput")

    # ── status ───────────────────────────────────────────────────────────

    def status(self) -> dict[str, Any]:
        """Content-free snapshot for status surfaces."""
        sample = self._last_sample
        baseline, count = self._registry.snapshot(self._route) if self._route else (None, 0)
        decode = sample.decode_tps if sample else None
        now = self._clock()
        if now < self._breaker_until:
            state = "circuit_breaker_open"
        elif self.pending:
            state = "pending"
        elif self._last_compaction and now - self._last_compaction.at < self.config.cooldown_seconds:
            state = "cooldown"
        else:
            state = "monitoring"
        return {
            "enabled": self.config.enabled, "state": state, "reason": self._pending_reason,
            "model": self._route[1] if self._route else None,
            "context_tokens": sample.context_tokens if sample else None,
            "decode_tps": decode, "prefill_tps": sample.prefill_tps if sample else None,
            "time_to_first_token_s": sample.time_to_first_token if sample else None,
            "telemetry_source": sample.source if sample else None,
            "baseline_tps": baseline, "baseline_samples": count,
            "baseline_confident": count >= self.config.baseline_min_samples,
            "performance_ratio": (decode / baseline) if decode and baseline else None,
            "slow_streak": len(self._slow_tps),
            "prefill_slow_streak": len(self._slow_prefill),
            "cache_miss_streak": self._cache_miss_streak,
            "cache_hit_ratio": sample.cache_hit_ratio if sample else None,
            "prefill_tokens": sample.prefill_tokens if sample else None,
            "prefill_seconds": sample.prefill_seconds if sample else None,
            "pending_signal": self.pending_signal,
            "session_budget": self.session_budget,
        }


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)
