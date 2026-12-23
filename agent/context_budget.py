"""Unified two-regime context budget resolver.

Splits context caps into two regimes to protect KV prompt caching while scaling
cleanly across 32K, 128K, 200K, and 1M+ token windows:

- **Regime A (Session-frozen static prefix budgets):**
  ``resolve_prefix_budgets(context_length, ...)`` depends *only* on the model's
  ``context_length`` (never ``used_tokens`` or remaining headroom), so static
  system-prompt prefixes remain byte-stable across turns.
- **Regime B (Dynamic per-turn budgets):**
  ``room_left_tokens(...)`` and ``resolve_dynamic_budget(...)`` size appended
  per-turn surfaces from both the window and live remaining headroom, shrinking
  automatically when the session gets tight (e.g. 78%+ full).

Optional user overrides live under ``context_budget:`` in ``config.yaml`` (read
via ``load_config_readonly()``, failing open on errors).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4
DEFAULT_RESERVE_FRACTION = 0.15


@dataclass(frozen=True)
class PrefixBudgets:
    """Session-frozen static prefix character budgets (Regime A)."""

    plugin_section_chars: int
    plugin_sections_total_chars: int
    context_file_chars: int


@dataclass(frozen=True)
class SurfaceSpec:
    """Scaling parameters for a dynamic per-turn surface (Regime B)."""

    name: str
    default_chars: int
    window_fraction: float
    room_fraction: float
    floor_chars: int
    ceiling_chars: int


_PREFIX_SPECS: dict[str, tuple[float, int, int]] = {
    # (window_fraction, floor_chars, ceiling_chars)
    "plugin_section_chars": (0.01, 4_000, 32_000),
    "plugin_sections_total_chars": (0.02, 8_000, 64_000),
    "context_file_chars": (0.06, 16_000, 200_000),
}

SURFACE_SPECS: dict[str, SurfaceSpec] = {
    "hook_context": SurfaceSpec(
        name="hook_context",
        default_chars=10_000,
        window_fraction=0.03,
        room_fraction=0.15,
        floor_chars=4_000,
        ceiling_chars=48_000,
    ),
    "subagent_summary": SurfaceSpec(
        name="subagent_summary",
        default_chars=24_000,
        window_fraction=0.06,
        room_fraction=0.50,
        floor_chars=2_000,
        ceiling_chars=128_000,
    ),
    "kanban_body": SurfaceSpec(
        name="kanban_body",
        default_chars=8_192,
        window_fraction=0.04,
        room_fraction=0.20,
        floor_chars=4_096,
        ceiling_chars=65_536,
    ),
    "kanban_field": SurfaceSpec(
        name="kanban_field",
        default_chars=4_096,
        window_fraction=0.02,
        room_fraction=0.10,
        floor_chars=2_048,
        ceiling_chars=32_768,
    ),
    "kanban_comment": SurfaceSpec(
        name="kanban_comment",
        default_chars=2_048,
        window_fraction=0.01,
        room_fraction=0.05,
        floor_chars=1_024,
        ceiling_chars=16_384,
    ),
    "cron_context": SurfaceSpec(
        name="cron_context",
        default_chars=8_000,
        window_fraction=0.03,
        room_fraction=0.15,
        floor_chars=4_000,
        ceiling_chars=64_000,
    ),
    "cron_script": SurfaceSpec(
        name="cron_script",
        default_chars=32_000,
        window_fraction=0.10,
        room_fraction=0.35,
        floor_chars=8_000,
        ceiling_chars=160_000,
    ),
    "file_read": SurfaceSpec(
        name="file_read",
        default_chars=100_000,
        window_fraction=0.18,
        room_fraction=0.40,
        floor_chars=8_000,
        ceiling_chars=250_000,
    ),
}


def _positive_int(value: Any) -> Optional[int]:
    """Return ``int(value)`` if *value* is a positive finite non-bool number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    iv = int(value)
    return iv if iv > 0 else None


def _positive_float(value: Any) -> Optional[float]:
    """Return ``float(value)`` if *value* is a positive finite non-bool number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fv = float(value)
    return fv if math.isfinite(fv) and fv > 0.0 else None


def load_context_budget_overrides() -> dict[str, Any]:
    """Load the optional ``context_budget:`` section from config.yaml.

    Fails open (returns ``{}``) on any read/parse error and does not cache at
    module level so multiplexed gateway profiles always see their own config.
    """
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
        if isinstance(cfg, Mapping):
            section = cfg.get("context_budget")
            if isinstance(section, Mapping):
                return dict(section)
    except Exception:
        logger.debug("Failed to load context_budget overrides", exc_info=True)
    return {}


def _clamp(value: int, floor: int, ceiling: int) -> int:
    return max(floor, min(ceiling, value))


def _prefix_override(overrides: Mapping[str, Any], key: str) -> Optional[int]:
    prefix_block = overrides.get("prefix")
    if isinstance(prefix_block, Mapping) and key in prefix_block:
        val = _positive_int(prefix_block.get(key))
        if val is not None:
            return val
    return _positive_int(overrides.get(key))


def resolve_prefix_budgets(
    context_length: int,
    *,
    overrides: Optional[Mapping[str, Any]] = None,
) -> PrefixBudgets:
    """Resolve Regime A (session-frozen, prompt-cache-safe) prefix budgets.

    Depends *only* on ``context_length`` (and optional static config overrides),
    never on ``used_tokens`` or remaining headroom.
    """
    eff_overrides = overrides if overrides is not None else load_context_budget_overrides()
    window_tokens = _positive_int(context_length) or 0
    window_chars = window_tokens * CHARS_PER_TOKEN

    resolved: dict[str, int] = {}
    explicit_total = False
    for key, (fraction, floor, ceiling) in _PREFIX_SPECS.items():
        ov = _prefix_override(eff_overrides, key)
        if ov is not None:
            resolved[key] = ov
            if key == "plugin_sections_total_chars":
                explicit_total = True
        else:
            resolved[key] = _clamp(int(window_chars * fraction), floor, ceiling)

    if not explicit_total and resolved["plugin_sections_total_chars"] < resolved["plugin_section_chars"]:
        resolved["plugin_sections_total_chars"] = resolved["plugin_section_chars"]

    return PrefixBudgets(
        plugin_section_chars=resolved["plugin_section_chars"],
        plugin_sections_total_chars=resolved["plugin_sections_total_chars"],
        context_file_chars=resolved["context_file_chars"],
    )


def room_left_tokens(
    context_length: int,
    used_tokens: Optional[int],
    max_output_tokens: int = 0,
    *,
    reserve_fraction: float = DEFAULT_RESERVE_FRACTION,
) -> int:
    """Unified remaining-headroom calculation in tokens (Regime B).

    When ``used_tokens is None`` (e.g. turn 1 before the first provider usage
    report), assumes a conservative fresh-turn headroom of
    ``int(context_length * (1 - reserve_fraction)) - max_output_tokens`` —
    never zero (for positive ``context_length``) and never ``None``.
    """
    ctx = _positive_int(context_length)
    if ctx is None:
        return 0
    raw_reserve = (
        float(reserve_fraction)
        if not isinstance(reserve_fraction, bool) and isinstance(reserve_fraction, (int, float))
        else DEFAULT_RESERVE_FRACTION
    )
    if not math.isfinite(raw_reserve):
        raw_reserve = DEFAULT_RESERVE_FRACTION
    reserve = min(0.95, max(0.0, raw_reserve))
    out_reserve = (
        max(0, int(max_output_tokens))
        if not isinstance(max_output_tokens, bool)
        and isinstance(max_output_tokens, (int, float))
        and math.isfinite(max_output_tokens)
        else 0
    )
    usable = int(ctx * (1.0 - reserve))
    if used_tokens is None:
        return max(1, usable - out_reserve)
    if (
        isinstance(used_tokens, bool)
        or not isinstance(used_tokens, (int, float))
        or not math.isfinite(used_tokens)
    ):
        used = 0
    else:
        used = max(0, int(used_tokens))
    return max(0, usable - used - out_reserve)


def _surface_override(overrides: Mapping[str, Any], surface: str) -> Any:
    surfaces_block = overrides.get("surfaces")
    if isinstance(surfaces_block, Mapping) and surface in surfaces_block:
        return surfaces_block.get(surface)
    return overrides.get(surface)


def resolve_dynamic_budget(
    surface: str,
    *,
    context_length: Optional[int] = None,
    used_tokens: Optional[int] = None,
    max_output_tokens: int = 0,
    count: int = 1,
    overrides: Optional[Mapping[str, Any]] = None,
) -> int:
    """Resolve a Regime B per-turn character budget for *surface*.

    Scales monotonically with ``context_length`` between safe floors and
    ceilings, splits across ``count`` sibling items, and shrinks automatically
    when ``used_tokens`` leaves tight headroom. When ``context_length`` is
    omitted (or non-positive), returns the surface's backward-compatible
    default unless overridden.
    """
    spec = SURFACE_SPECS.get(surface)
    if spec is None:
        raise ValueError(f"Unknown context budget surface: {surface!r}")

    eff_overrides = overrides if overrides is not None else load_context_budget_overrides()
    raw_override = _surface_override(eff_overrides, surface)

    explicit_max: Optional[int] = None
    window_fraction = spec.window_fraction
    room_fraction = spec.room_fraction
    floor_chars = spec.floor_chars
    ceiling_chars = spec.ceiling_chars

    if isinstance(raw_override, Mapping):
        explicit_max = _positive_int(raw_override.get("max_chars"))
        window_fraction = _positive_float(raw_override.get("window_fraction")) or window_fraction
        room_fraction = _positive_float(raw_override.get("room_fraction")) or room_fraction
        floor_chars = _positive_int(raw_override.get("floor_chars")) or floor_chars
        ceiling_chars = _positive_int(raw_override.get("ceiling_chars")) or ceiling_chars
        ceiling_chars = max(ceiling_chars, floor_chars)
    else:
        explicit_max = _positive_int(raw_override)

    ctx = _positive_int(context_length)
    n_items = _positive_int(count) or 1

    if explicit_max is not None:
        if ctx is None or used_tokens is None:
            return explicit_max
        room_tok = room_left_tokens(ctx, used_tokens, max_output_tokens)
        room_cap = int(room_tok * CHARS_PER_TOKEN * room_fraction) // n_items
        return max(min(explicit_max, floor_chars), min(explicit_max, room_cap))

    if ctx is None:
        return spec.default_chars

    window_chars = ctx * CHARS_PER_TOKEN
    window_budget = int(window_chars * window_fraction) // n_items
    room_tok = room_left_tokens(ctx, used_tokens, max_output_tokens)
    room_budget = int(room_tok * CHARS_PER_TOKEN * room_fraction) // n_items
    return _clamp(min(window_budget, room_budget), floor_chars, ceiling_chars)


__all__ = [
    "CHARS_PER_TOKEN",
    "DEFAULT_RESERVE_FRACTION",
    "SURFACE_SPECS",
    "PrefixBudgets",
    "SurfaceSpec",
    "load_context_budget_overrides",
    "resolve_dynamic_budget",
    "resolve_prefix_budgets",
    "room_left_tokens",
]
