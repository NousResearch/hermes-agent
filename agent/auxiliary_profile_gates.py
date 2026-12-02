"""Provider-profile predicates the auxiliary client routes on."""

from __future__ import annotations

from typing import Any


PROFILE_REASONING_KEYS = {
    "reasoning", "reasoning_effort", "thinking", "thinking_config", "thinkingconfig",
    "thinking_budget", "thinkingbudget", "enable_thinking", "think", "verbosity",
    # Adaptive Claude emits this beside ``thinking``. Leaving it off the strip set
    # removes ``thinking`` and strands ``output_config``, so the retry is still a
    # reasoning payload and the ladder cannot classify the next 400.
    "output_config",
}


def contains_profile_reasoning_fields(value: Any) -> bool:
    """Return whether a profile payload contains a reasoning wire control (recursive)."""
    if not isinstance(value, dict):
        return False
    return any(
        str(key).strip().lower() in PROFILE_REASONING_KEYS or contains_profile_reasoning_fields(nested)
        for key, nested in value.items()
    )


def profile_forwards_max_tokens(provider_norm: str) -> bool:
    """Whether the provider's profile declares that its wire honors an explicit ``max_tokens``."""
    try:
        from providers import get_provider_profile
        profile = get_provider_profile(provider_norm)
    except Exception:  # health: allow BLE001 -- lazy plugin discovery must not break cap routing
        return False
    return profile is not None and bool(profile.forwards_max_tokens)
