"""Eviction-aware rent-or-buy scheduler (``LazySweep_q``, arXiv:2612.28038) for proactive pruning.

Decouples marking stale tool results as dead from mutating the serialized prompt. Under prefix
caching, rewriting a prompt suffix at cut ``c`` pays a one-time re-prefill buy cost ``K_t(c)`` to
stop paying per-turn attention rent on dead tool outputs behind ``c``. ``LazySweepState`` tracks
accumulated dead-token rent ``p_i`` per prunable segment and scans candidate suffix cuts deepest
first, committing a sweep only when cumulative rent reaches the Corollary-1 eviction-adjusted buy
cost ``R_t(c) >= K_t(c)``.

Pure Python module with zero import-time side effects; all state lives on ``LazySweepState``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

PROACTIVE_PRUNE_POLICY_FIXED = "fixed"
PROACTIVE_PRUNE_POLICY_LAZYSWEEP = "lazysweep"
VALID_PROACTIVE_PRUNE_POLICIES = frozenset({
    PROACTIVE_PRUNE_POLICY_FIXED,
    PROACTIVE_PRUNE_POLICY_LAZYSWEEP,
})


def parse_proactive_prune_policy(
    raw: Any, *, logger_fn: Callable[..., None] | None = None,
) -> str:
    """Normalize ``compression.proactive_prune_policy`` to ``"fixed"`` or ``"lazysweep"``."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return PROACTIVE_PRUNE_POLICY_FIXED
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        if normalized in VALID_PROACTIVE_PRUNE_POLICIES:
            return normalized
    if callable(logger_fn):
        logger_fn(
            "Invalid compression.proactive_prune_policy=%r; using %r. "
            "Valid values are: fixed, lazysweep.",
            raw,
            PROACTIVE_PRUNE_POLICY_FIXED,
        )
    return PROACTIVE_PRUNE_POLICY_FIXED


@dataclass(frozen=True, slots=True)
class LazySweepCostModel:
    """Lemma-2 local engine latency model (Eq. 4) with optional linear price-ratio mode.

    Default coefficients reflect a fast local GPU serving profile (ms/tok and ms/tok^2); setting
    ``linear_kappa`` switches to the Lemma-1 linear prefix-cache pricing model ``kappa = w / r``.
    """

    lam_ms: float = 0.45e-3
    alpha_ms: float = 0.10
    alpha2_ms: float = 4.0e-6
    gamma_ms: float = 45.0e-6
    linear_kappa: float | None = None

    def rent_rate(
        self,
        uncached_tokens: int,
        output_tokens: float,
        eviction_q: float = 0.0,
        ctx_tokens: int = 0,
    ) -> float:
        """Per-dead-token rent rate at one call (Lemma 2 + Corollary 1 eviction share ``q``)."""
        q = min(1.0, max(0.0, float(eviction_q)))
        if self.linear_kappa is not None:
            w = max(1.0 + 1e-6, float(self.linear_kappa))
            return 1.0 + (w - 1.0) * q
        u = max(0, int(uncached_tokens))
        ctx = max(0, int(ctx_tokens))
        out = max(0.0, float(output_tokens))
        eff_u = u + q * ctx
        base_r = self.lam_ms + self.alpha2_ms * eff_u + self.gamma_ms * out
        if q <= 0.0:
            return base_r
        reload_extra = max(0.0, self.alpha_ms - self.lam_ms) + self.alpha2_ms * ctx
        return base_r + q * reload_extra

    def sweep_price(
        self, retained_after_cut: int, prefix_before_cut: int, eviction_q: float = 0.0,
    ) -> float:
        """One-time suffix rewrite buy cost ``K_t(c)`` scaled by Corollary-1 ``(1 - q)``."""
        retained = max(0, int(retained_after_cut))
        if retained <= 0:
            return 0.0
        q = min(1.0, max(0.0, float(eviction_q)))
        if self.linear_kappa is not None:
            w_minus_r = max(0.0, float(self.linear_kappa) - 1.0)
            return w_minus_r * retained * (1.0 - q)
        prefix = max(0, int(prefix_before_cut))
        raw = (
            max(0.0, self.alpha_ms - self.lam_ms) * retained
            + self.alpha2_ms * retained * (prefix + 0.5 * retained)
        )
        return raw * (1.0 - q)


@dataclass(slots=True)
class PrunableSegment:
    """One prunable tool-result message tracked by ``LazySweepState``."""

    index: int
    key: str
    full_tokens: int
    stub_tokens: int
    dead: bool = True
    rent: float = 0.0

    @property
    def reclaimable_tokens(self) -> int:
        return max(0, self.full_tokens - self.stub_tokens) if self.dead else 0


@dataclass(frozen=True, slots=True)
class LazySweepDecision:
    """Result of one deepest-suffix-first break-even cut scan."""

    should_sweep: bool
    cut_index: int | None
    cumulative_rent: float
    buy_cost: float
    retained_after_cut: int
    prefix_before_cut: int
    rent_rate: float
    eviction_q: float
    swept_keys: tuple[str, ...] = ()


@dataclass
class LazySweepState:
    """Stateful ``LazySweep_q`` rent-or-buy scheduler for one conversation session."""

    cost_model: LazySweepCostModel = field(default_factory=LazySweepCostModel)
    eviction_ewma_alpha: float = 0.3
    initial_output_tokens: float = 256.0
    eviction_q: float = 0.0
    eviction_observations: int = 0
    mean_output_tokens: float = 256.0
    output_observations: int = 0
    last_prompt_tokens: int = 0
    watermark_index: int = 0
    sweep_count: int = 0
    _rent_by_key: dict[str, float] = field(default_factory=dict)
    _expected_cached_after_sweep: int | None = None

    def reset(self) -> None:
        """Clear per-session rent, watermark, and prefix-cache telemetry."""
        self._rent_by_key.clear()
        self._expected_cached_after_sweep = None
        self.eviction_q = 0.0
        self.eviction_observations = 0
        self.mean_output_tokens = self.initial_output_tokens
        self.output_observations = 0
        self.last_prompt_tokens = 0
        self.watermark_index = 0
        self.sweep_count = 0

    def rent_for(self, key: str) -> float:
        """Return currently accumulated rent for *key* (0.0 if unseen)."""
        return self._rent_by_key.get(key, 0.0)

    def observe_cache_hit(
        self,
        prompt_tokens: int,
        cached_tokens: int | None,
        expected_cached_tokens: int | None = None,
        *,
        output_tokens: int | None = None,
    ) -> float:
        """Fold one response's prompt/cache telemetry into bounded EWMA ``eviction_q``.

        Gracefully leaves ``eviction_q`` unchanged when cache telemetry is absent or no reusable
        prefix was expected yet. An intentional sweep caps the next call's expected prefix to its
        untouched head so self-induced cache invalidation never inflates ``eviction_q``.
        """
        if output_tokens is not None and not isinstance(output_tokens, bool) and output_tokens >= 0:
            self.output_observations += 1
            n = self.output_observations
            self.mean_output_tokens = (
                float(output_tokens) if n == 1
                else self.mean_output_tokens + (float(output_tokens) - self.mean_output_tokens) / n
            )

        prompt = max(0, int(prompt_tokens or 0))
        expected = expected_cached_tokens
        if expected is None:
            if self._expected_cached_after_sweep is not None:
                expected = min(self._expected_cached_after_sweep, prompt)
            elif self.last_prompt_tokens > 0:
                expected = min(self.last_prompt_tokens, prompt)
            else:
                expected = 0
        self._expected_cached_after_sweep = None
        self.last_prompt_tokens = prompt

        if cached_tokens is None or isinstance(cached_tokens, bool) or expected <= 0 or prompt <= 0:
            return self.eviction_q

        clamped_cached = max(0, min(int(cached_tokens), int(expected)))
        instant_q = 1.0 - (clamped_cached / float(expected))
        alpha = min(1.0, max(0.0, float(self.eviction_ewma_alpha)))
        updated = alpha * instant_q + (1.0 - alpha) * self.eviction_q
        self.eviction_q = min(1.0, max(0.0, updated))
        self.eviction_observations += 1
        return self.eviction_q

    def select_cut_index(
        self,
        segment_live_tokens: Sequence[int],
        dead_segments: Sequence[PrunableSegment],
        *,
        uncached_tokens: int = 0,
        eviction_q: float | None = None,
        full_sweep_only: bool = False,
    ) -> LazySweepDecision:
        """Deepest-suffix-first break-even cut scan (``R_t(c_j) >= K_t(c_j)``)."""
        q = self.eviction_q if eviction_q is None else min(1.0, max(0.0, float(eviction_q)))
        n_segs = len(segment_live_tokens)
        eligible = sorted(
            (s for s in dead_segments if s.dead and s.reclaimable_tokens > 0 and 0 <= s.index < n_segs),
            key=lambda s: s.index,
        )
        if not eligible:
            return LazySweepDecision(False, None, 0.0, 0.0, 0, 0, 0.0, q)

        total_live = sum(max(0, int(tok)) for tok in segment_live_tokens)
        total_dead = sum(s.reclaimable_tokens for s in eligible)
        r_hat = self.cost_model.rent_rate(
            uncached_tokens=uncached_tokens,
            output_tokens=self.mean_output_tokens,
            eviction_q=q,
            ctx_tokens=total_live + total_dead,
        )

        # Suffix sums of ideal live tokens for every segment position.
        suffix_live = [0] * n_segs
        running = 0
        for idx in range(n_segs - 1, -1, -1):
            running += max(0, int(segment_live_tokens[idx]))
            suffix_live[idx] = running

        # Cumulative suffix rent R_t(c_j) = sum_{m >= j} (p_{c_m} + r_hat * g_{c_m}).
        k = len(eligible)
        suffix_rent = [0.0] * k
        acc = 0.0
        for j in range(k - 1, -1, -1):
            seg = eligible[j]
            paid = self._rent_by_key.get(seg.key, seg.rent)
            acc += paid + r_hat * seg.reclaimable_tokens
            suffix_rent[j] = acc

        scan_limit = 1 if full_sweep_only else k
        first_buy = 0.0
        first_retained = 0
        first_prefix = 0
        for j in range(scan_limit):
            cut = eligible[j].index
            retained = suffix_live[cut]
            prefix = max(0, total_live - retained)
            buy_cost = self.cost_model.sweep_price(retained, prefix, eviction_q=q)
            if j == 0:
                first_buy, first_retained, first_prefix = buy_cost, retained, prefix
            if suffix_rent[j] >= buy_cost:
                swept_keys = tuple(s.key for s in eligible[j:])
                return LazySweepDecision(
                    should_sweep=True,
                    cut_index=cut,
                    cumulative_rent=suffix_rent[j],
                    buy_cost=buy_cost,
                    retained_after_cut=retained,
                    prefix_before_cut=prefix,
                    rent_rate=r_hat,
                    eviction_q=q,
                    swept_keys=swept_keys,
                )

        return LazySweepDecision(
            should_sweep=False,
            cut_index=None,
            cumulative_rent=suffix_rent[0],
            buy_cost=first_buy,
            retained_after_cut=first_retained,
            prefix_before_cut=first_prefix,
            rent_rate=r_hat,
            eviction_q=q,
        )

    def accumulate_rent(
        self,
        dead_segments: Sequence[PrunableSegment],
        *,
        uncached_tokens: int = 0,
        total_live_tokens: int = 0,
        output_tokens: float | None = None,
        eviction_q: float | None = None,
    ) -> float:
        """Accrue one turn of dead-token rent across all currently unswept dead segments."""
        q = self.eviction_q if eviction_q is None else min(1.0, max(0.0, float(eviction_q)))
        eligible = [s for s in dead_segments if s.dead and s.reclaimable_tokens > 0]
        if not eligible:
            self._rent_by_key.clear()
            return 0.0
        total_dead = sum(s.reclaimable_tokens for s in eligible)
        out_tok = self.mean_output_tokens if output_tokens is None else float(output_tokens)
        r_t = self.cost_model.rent_rate(
            uncached_tokens=uncached_tokens,
            output_tokens=out_tok,
            eviction_q=q,
            ctx_tokens=max(0, int(total_live_tokens)) + total_dead,
        )
        live_keys: set[str] = set()
        for seg in eligible:
            live_keys.add(seg.key)
            prev = self._rent_by_key.get(seg.key, seg.rent)
            updated = prev + r_t * seg.reclaimable_tokens
            self._rent_by_key[seg.key] = updated
            seg.rent = updated
        # Drop entries for messages that are no longer unswept dead segments.
        for stale in list(self._rent_by_key):
            if stale not in live_keys:
                del self._rent_by_key[stale]
        return r_t

    def record_sweep(
        self,
        cut_index: int,
        swept_keys: Iterable[str],
        *,
        expected_cached_prefix_tokens: int | None = None,
    ) -> None:
        """Clear rent for swept segments and advance the sweep watermark."""
        for key in swept_keys:
            self._rent_by_key.pop(key, None)
        self.watermark_index = max(self.watermark_index, int(cut_index))
        self.sweep_count += 1
        if expected_cached_prefix_tokens is not None:
            self._expected_cached_after_sweep = max(0, int(expected_cached_prefix_tokens))


def _segment_key(index: int, msg: dict[str, Any]) -> str:
    tool_call_id = msg.get("tool_call_id")
    if isinstance(tool_call_id, str) and tool_call_id:
        return f"tc:{tool_call_id}"
    return f"idx:{index}:{msg.get('role', '')}"


def extract_prunable_segments(
    messages: Sequence[dict[str, Any]],
    pruned_msgs: Sequence[dict[str, Any]],
    token_estimator: Callable[[dict[str, Any]], int],
) -> tuple[list[int], list[PrunableSegment]]:
    """Build ``(segment_live_tokens, dead_segments)`` from original vs candidate-pruned transcripts."""
    segment_live_tokens: list[int] = []
    dead_segments: list[PrunableSegment] = []
    for idx, (orig, repl) in enumerate(zip(messages, pruned_msgs)):
        full_tok = max(0, int(token_estimator(orig)))
        if orig is not repl and orig != repl:
            stub_tok = max(0, int(token_estimator(repl)))
            if full_tok > stub_tok:
                segment_live_tokens.append(stub_tok)
                dead_segments.append(
                    PrunableSegment(
                        index=idx,
                        key=_segment_key(idx, orig),
                        full_tokens=full_tok,
                        stub_tokens=stub_tok,
                        dead=True,
                    )
                )
                continue
        segment_live_tokens.append(full_tok)
    return segment_live_tokens, dead_segments
