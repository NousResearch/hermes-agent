"""Per-agent adaptive compression decisions.

Flow: :meth:`AdaptiveCompressionController.observe` runs after every completed model call with one
:class:`~agent.adaptive_compression.telemetry.InferenceSample`. Degraded samples at a large context
build a streak; a streak of ``consecutive_slow_samples`` records a PENDING request. Nothing is
interrupted: the post-tool gate asks :meth:`due` at the next safe boundary (all tool results appended,
no request in flight) and, when it says yes, runs the existing compressor with
``trigger="adaptive_performance"`` and reports back through :meth:`finish`. The next samples then
judge whether the compaction restored throughput; repeated ineffective compactions open a temporary
circuit breaker. Static threshold compaction and every existing breaker stay in charge of safety.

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
from agent.adaptive_compression.telemetry import InferenceSample

logger = logging.getLogger("agent.adaptive_compression")

ADAPTIVE_TRIGGER = "adaptive_performance"
# Samples judged per effectiveness verdict, after the first post-compaction call is skipped as the
# cold-cache re-prefill of the rewritten prompt.
_EFFECTIVENESS_SAMPLES = 2
_BREAKER_COOLDOWN_MULTIPLIER = 6
_MIN_BREAKER_SECONDS = 600.0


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
        self._pending_reason: Optional[str] = None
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
        self._track_effectiveness(sample, decode, long_enough, concurrent)
        if concurrent:
            # Shared backend: a slow call says nothing about this context; neither learn nor count it.
            self._emit("concurrent_inference", logging.DEBUG, tps=decode, context=sample.context_tokens)
            return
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

    def _is_degraded(self, decode: float) -> tuple[bool, Optional[float]]:
        cfg = self.config
        assert self._route is not None
        median, count = self._registry.snapshot(self._route)
        baseline = median if median is not None and count >= cfg.baseline_min_samples else None
        absolute = decode < cfg.min_tokens_per_second
        relative = baseline is not None and decode < cfg.relative_speed_threshold * baseline
        if cfg.threshold_mode == "absolute":
            return absolute, baseline
        if cfg.threshold_mode == "relative":
            return relative, baseline
        return absolute and (relative or baseline is None), baseline

    def _judge_large_context(self, sample: InferenceSample, decode: float) -> None:
        degraded, baseline = self._is_degraded(decode)
        if not degraded:
            self._slow_tps.clear()
            return
        self._slow_tps.append(decode)
        streak = len(self._slow_tps)
        self._emit("degradation_detected", tps=decode, baseline=baseline, context=sample.context_tokens,
                   streak=streak, needed=self.config.consecutive_slow_samples)
        if streak < self.config.consecutive_slow_samples or self.pending:
            return
        block = self._block_reason(sample.context_tokens)
        if block:
            self._skip(block, context=sample.context_tokens)
            return
        self._pending_reason = "sustained_decode_degradation"
        self._last_skip_reason = None
        self._emit("requested", reason=self._pending_reason, tps=statistics.median(self._slow_tps),
                   baseline=baseline, context=sample.context_tokens)

    # ── gate ─────────────────────────────────────────────────────────────

    def _block_reason(self, context_tokens: int) -> Optional[str]:
        cfg, now = self.config, self._clock()
        if now < self._breaker_until:
            return "circuit_breaker_open"
        last = self._last_compaction
        if last is not None:
            if now - last.at < cfg.cooldown_seconds:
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
        block = self._block_reason(context_tokens)
        if block:
            self._pending_reason = None
            self._skip(block, context=context_tokens)
            return False
        self._emit("started", reason=self._pending_reason, context=context_tokens,
                   tps=statistics.median(self._slow_tps) if self._slow_tps else None)
        return True

    def describe_pending(self) -> str:
        """One status line for the surface printing the compaction notice (no content, numbers only)."""
        tps = statistics.median(self._slow_tps) if self._slow_tps else None
        baseline = self._registry.snapshot(self._route)[0] if self._route else None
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
        self._slow_tps.clear()

    def _start_compaction(self, *, adaptive: bool, tokens_before: int) -> None:
        degraded = statistics.median(self._slow_tps) if self._slow_tps else None
        # A threshold compaction with no degraded window has nothing to judge; it still starts the cooldown.
        self._last_compaction = _Compaction(at=self._clock(), adaptive=adaptive, tokens_before=tokens_before,
                                            degraded_tps=degraded, judged=degraded is None and not adaptive)
        self._pending_reason = None
        self._slow_tps.clear()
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
        }


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)
