"""Settings for the memagent plugin.

All values live under ``plugins.entries.memagent.settings`` (the plugin manifest's
``config_schema`` documents them and the Desktop settings form renders it). Each value is
clamped here as well, so a hand-edited ``config.yaml`` can never produce a budget that
starves the prompt or a store that grows without bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

# ``ctx.get_config(key, default)`` reads one plugin-relative setting.
Getter = Callable[[str, Any], Any]


def _int(getter: Getter, key: str, default: int, *, minimum: int, maximum: int) -> int:
    try:
        value = int(getter(key, default))
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def _float(getter: Getter, key: str, default: float, *, minimum: float, maximum: float) -> float:
    try:
        value = float(getter(key, default))
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def _bool(getter: Getter, key: str, default: bool) -> bool:
    value = getter(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return default if value is None else bool(value)


@dataclass(frozen=True)
class Settings:
    """Tunables for recall, curation and bookkeeping."""

    # Recall budget: characters the memory packet may add to one user message.
    budget_chars: int = 1200
    # On-disk caps.
    project_char_limit: int = 6000
    global_char_limit: int = 3000
    max_thoughts: int = 40
    max_project_entries: int = 60
    max_global_entries: int = 40
    max_entry_chars: int = 320
    # Curation cadence and input size.
    curate_every_turns: int = 1
    min_turn_chars: int = 120
    max_turn_chars: int = 6000
    max_promotions_per_turn: int = 3
    distill_every: int = 5
    # Continuity between conversations in the same project.
    carry_over_hours: int = 72
    # Behaviour switches.
    auto_enable_projects: bool = False
    include_global: bool = True
    redact_secrets: bool = True
    llm_temperature: float = 0.1
    llm_max_tokens: int = 900

    @classmethod
    def load(cls, getter: Getter) -> Settings:
        defaults = cls()
        return cls(
            budget_chars=_int(getter, "budget_chars", defaults.budget_chars, minimum=200, maximum=8000),
            project_char_limit=_int(
                getter, "project_char_limit", defaults.project_char_limit, minimum=500, maximum=40000),
            global_char_limit=_int(
                getter, "global_char_limit", defaults.global_char_limit, minimum=500, maximum=40000),
            max_thoughts=_int(getter, "max_thoughts", defaults.max_thoughts, minimum=6, maximum=200),
            max_project_entries=_int(
                getter, "max_project_entries", defaults.max_project_entries, minimum=5, maximum=500),
            max_global_entries=_int(
                getter, "max_global_entries", defaults.max_global_entries, minimum=5, maximum=500),
            max_entry_chars=_int(
                getter, "max_entry_chars", defaults.max_entry_chars, minimum=60, maximum=2000),
            curate_every_turns=_int(
                getter, "curate_every_turns", defaults.curate_every_turns, minimum=1, maximum=20),
            min_turn_chars=_int(getter, "min_turn_chars", defaults.min_turn_chars, minimum=0, maximum=20000),
            max_turn_chars=_int(
                getter, "max_turn_chars", defaults.max_turn_chars, minimum=500, maximum=40000),
            max_promotions_per_turn=_int(
                getter, "max_promotions_per_turn", defaults.max_promotions_per_turn, minimum=1, maximum=20),
            distill_every=_int(getter, "distill_every", defaults.distill_every, minimum=1, maximum=100),
            carry_over_hours=_int(
                getter, "carry_over_hours", defaults.carry_over_hours, minimum=0, maximum=8760),
            auto_enable_projects=_bool(getter, "auto_enable_projects", defaults.auto_enable_projects),
            include_global=_bool(getter, "include_global", defaults.include_global),
            redact_secrets=_bool(getter, "redact_secrets", defaults.redact_secrets),
            llm_temperature=_float(
                getter, "llm_temperature", defaults.llm_temperature, minimum=0.0, maximum=1.0),
            llm_max_tokens=_int(getter, "llm_max_tokens", defaults.llm_max_tokens, minimum=128, maximum=4000),
        )
