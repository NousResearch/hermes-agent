"""``compression.adaptive`` config: one frozen dataclass, parsed where the config enters.

Defaults here MUST match ``DEFAULT_CONFIG["compression"]["adaptive"]``. Invalid values never raise
into agent construction: each one logs a warning naming the key and the accepted range, and the
default is used instead (the same fail-safe convention as the other ``compression.*`` keys).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Callable, Mapping

from agent.adaptive_compression.telemetry import MIN_PREFILL_TOKENS_FOR_RATE
from utils import is_truthy_value

THRESHOLD_MODES = ("absolute", "relative", "combined")


@dataclass(frozen=True)
class AdaptiveCompressionConfig:
    """Validated adaptive-trigger settings (see the developer guide for each key)."""

    enabled: bool = False
    # Only evaluate local/LAN inference servers; a slow cloud route is never a context problem we own.
    local_only: bool = True
    # Never act below this many prompt tokens: small contexts are not what makes a model slow.
    min_context_tokens: int = 65_536
    # Absolute decode floor in tokens/second.
    min_tokens_per_second: float = 8.0
    # Relative floor: decode speed below this fraction of the healthy baseline counts as degraded.
    relative_speed_threshold: float = 0.35
    # absolute | relative | combined (absolute AND, once a baseline is confident, relative).
    threshold_mode: str = "combined"
    # Degraded samples in a row before a compaction is requested.
    consecutive_slow_samples: int = 3
    # Responses shorter than this many output tokens are too noisy to judge decode speed.
    min_generated_tokens: int = 128
    # Healthy samples needed before the baseline is trusted.
    baseline_min_samples: int = 5
    # Seconds after any compaction during which adaptive compaction does not fire again.
    cooldown_seconds: float = 300.0
    # Prompt growth (tokens) required since the last compaction before adaptive compaction re-fires.
    min_context_growth_since_compression: int = 16_384
    # Post-compaction decode speed must improve by at least this factor to count as effective.
    min_speed_improvement_ratio: float = 1.2
    # Ineffective adaptive compactions in a row before the circuit breaker pauses the trigger.
    max_ineffective_attempts: int = 2

    # ── prefill / hysteresis (all off by default: the decode-only behaviour above is unchanged) ──
    # Judge prefill separately from decode, using uncached prefill throughput (cache hits excluded).
    prefill_evaluation: bool = False
    # Uncached prefill throughput floor in tokens/second.
    min_prefill_tokens_per_second: float = 250.0
    # Per-request prefill time budget in seconds (0 = off): slower prefills count as degraded.
    max_prefill_seconds: float = 0.0
    # A request must prefill at least this many uncached tokens before its prefill speed is judged.
    min_prefill_tokens: int = 8192
    # Recovery band: a sample only clears a degradation streak once it is this factor above the floor;
    # samples between the floor and floor*hysteresis hold the streak (1.0 = no band, the old behaviour).
    recovery_hysteresis: float = 1.0
    # Token-based guard: at or above this many prompt tokens compaction is requested regardless of
    # throughput (0 = off). Still bounded by the growth guard and the circuit breaker, not by cooldown.
    force_at_context_tokens: int = 0

    # ── cache-aware compression ──
    # Prefer compacting right after a large cache miss (the re-prefill is already being paid) once a
    # degradation streak has started, and keep a stable head so the server can restore its prefix cache.
    cache_aware: bool = False
    # Head tokens kept byte-identical across an adaptive compaction (0 = compressor default head only).
    stable_prefix_tokens: int = 0
    # Prefix-cache snapshot spacing of the backend (Ollama MLX: 8192); the stable head is aligned to it.
    cache_snapshot_interval: int = 8192

    # ── process-wide resource manager (shared local backend) ──
    resource_manager: bool = False
    # Prompt-token budget shared by all active sessions on one backend (0 = off).
    global_token_budget: int = 0
    # Fixed per-session cap (0 = derive from global_token_budget / active sessions).
    session_token_budget: int = 0
    # Serialize prefills on one backend across Hermes processes (released at the first streamed token).
    prefill_lock: bool = True
    # Longest wait for the prefill lock before the request proceeds anyway (backpressure, never a deadlock).
    prefill_lock_timeout_seconds: float = 120.0
    # A session counts as active for budgeting while its heartbeat is younger than this.
    session_idle_seconds: float = 900.0


def _int_at_least(minimum: int, maximum: int | None = None) -> Callable[[Any], int | None]:
    def parse(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
            return None
        value = int(value)
        if value < minimum or (maximum is not None and value > maximum):
            return None
        return value
    return parse


def _float_range(low: float, high: float | None, *, low_inclusive: bool = True) -> Callable[[Any], float | None]:
    def parse(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        value = float(value)
        if value != value or (value < low if low_inclusive else value <= low):  # NaN fails too
            return None
        if high is not None and value > high:
            return None
        return value
    return parse


def _bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"1", "0", "true", "false", "yes", "no", "on", "off"}:
        return is_truthy_value(value)
    return None


def _mode(value: Any) -> str | None:
    text = str(value).strip().lower() if isinstance(value, str) else ""
    return text if text in THRESHOLD_MODES else None


# key -> (parser returning None when invalid, human-readable requirement)
_PARSERS: dict[str, tuple[Callable[[Any], Any], str]] = {
    "enabled": (_bool, "a boolean"),
    "local_only": (_bool, "a boolean"),
    "min_context_tokens": (_int_at_least(0), "an integer >= 0"),
    "min_tokens_per_second": (_float_range(0.0, None, low_inclusive=False), "a number > 0"),
    "relative_speed_threshold": (_float_range(0.0, 1.0, low_inclusive=False), "a number in (0, 1]"),
    "threshold_mode": (_mode, "one of " + ", ".join(THRESHOLD_MODES)),
    "consecutive_slow_samples": (_int_at_least(1, 50), "an integer in [1, 50]"),
    "min_generated_tokens": (_int_at_least(1), "an integer >= 1"),
    "baseline_min_samples": (_int_at_least(1, 32), "an integer in [1, 32]"),
    "cooldown_seconds": (_float_range(0.0, None), "a number >= 0"),
    "min_context_growth_since_compression": (_int_at_least(0), "an integer >= 0"),
    "min_speed_improvement_ratio": (_float_range(1.0, None), "a number >= 1.0"),
    "max_ineffective_attempts": (_int_at_least(1, 20), "an integer in [1, 20]"),
    "prefill_evaluation": (_bool, "a boolean"),
    "min_prefill_tokens_per_second": (_float_range(0.0, None, low_inclusive=False), "a number > 0"),
    "max_prefill_seconds": (_float_range(0.0, None), "a number >= 0"),
    "min_prefill_tokens": (_int_at_least(MIN_PREFILL_TOKENS_FOR_RATE), f"an integer >= {MIN_PREFILL_TOKENS_FOR_RATE}"),
    "recovery_hysteresis": (_float_range(1.0, 3.0), "a number in [1.0, 3.0]"),
    "force_at_context_tokens": (_int_at_least(0), "an integer >= 0"),
    "cache_aware": (_bool, "a boolean"),
    "stable_prefix_tokens": (_int_at_least(0), "an integer >= 0"),
    "cache_snapshot_interval": (_int_at_least(1), "an integer >= 1"),
    "resource_manager": (_bool, "a boolean"),
    "global_token_budget": (_int_at_least(0), "an integer >= 0"),
    "session_token_budget": (_int_at_least(0), "an integer >= 0"),
    "prefill_lock": (_bool, "a boolean"),
    "prefill_lock_timeout_seconds": (_float_range(0.0, 3600.0), "a number in [0, 3600]"),
    "session_idle_seconds": (_float_range(1.0, None), "a number >= 1"),
}


def parse_adaptive_config(raw: Any) -> tuple[AdaptiveCompressionConfig, list[str]]:
    """``compression.adaptive`` -> ``(config, warnings)``. Missing section or ``null`` = disabled defaults.

    A non-mapping section disables the feature; an invalid key keeps its default; an unknown key is
    reported and ignored. Warnings are plain text for the caller to log.
    """
    if raw is None:
        return AdaptiveCompressionConfig(), []
    if not isinstance(raw, Mapping):
        return AdaptiveCompressionConfig(), [
            f"compression.adaptive must be a mapping, got {type(raw).__name__}; adaptive compression stays disabled."
        ]
    values: dict[str, Any] = {}
    warnings: list[str] = []
    for key, value in raw.items():
        spec = _PARSERS.get(str(key))
        if spec is None:
            warnings.append(f"compression.adaptive.{key} is not a known key and is ignored.")
            continue
        parser, requirement = spec
        parsed = parser(value)
        if parsed is None:
            default = getattr(AdaptiveCompressionConfig, str(key))
            warnings.append(
                f"Invalid compression.adaptive.{key}={value!r}: must be {requirement}; using {default!r}."
            )
            continue
        values[str(key)] = parsed
    return AdaptiveCompressionConfig(**values), warnings
