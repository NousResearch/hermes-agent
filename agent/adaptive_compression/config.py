"""``compression.adaptive`` config: one frozen dataclass, parsed where the config enters.

Defaults here MUST match ``DEFAULT_CONFIG["compression"]["adaptive"]``. Invalid values never raise
into agent construction: each one logs a warning naming the key and the accepted range, and the
default is used instead (the same fail-safe convention as the other ``compression.*`` keys).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Callable, Mapping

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
