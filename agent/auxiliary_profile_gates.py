"""Provider-profile predicates the auxiliary client routes on."""

from __future__ import annotations

from typing import Any


PROFILE_REASONING_KEYS = {
    "reasoning", "reasoning_effort", "thinking", "thinking_config", "thinkingconfig",
    "thinking_budget", "thinkingbudget", "enable_thinking", "think", "verbosity",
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


def merge_extra_body_mapping(target: dict[str, Any], incoming: dict[str, Any]) -> None:
    """Merge *incoming* into *target*, recursively combining dict values without mutating inputs."""
    for key, value in incoming.items():
        existing = target.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged_nested = dict(existing)
            merge_extra_body_mapping(merged_nested, value)
            target[key] = merged_nested
        else:
            target[key] = value


def resolve_aux_extra_body_reasoning(
    extra_body: dict[str, Any] | None,
    *,
    projection_body: dict[str, Any],
    projection_reasoning_extra: dict[str, Any],
    projection_top_level: dict[str, Any],
    projection_handles_reasoning: bool,
    reasoning_config: dict[str, Any] | None,
    caller_disabled: bool = False,
) -> dict[str, Any]:
    """Merge caller/task extra_body with profile body and reasoning without conflicting controls."""
    merged = dict(extra_body or {})
    disabled = caller_disabled or (isinstance(reasoning_config, dict) and reasoning_config.get("enabled") is False)
    emits_reasoning = (
        contains_profile_reasoning_fields(projection_body)
        or contains_profile_reasoning_fields(projection_reasoning_extra)
        or contains_profile_reasoning_fields(projection_top_level)
        or (not projection_handles_reasoning and isinstance(reasoning_config, dict))
    )
    if disabled:
        merged = {k: v for k, v in merged.items() if str(k).strip().lower() not in PROFILE_REASONING_KEYS}
    elif reasoning_config is not None and emits_reasoning:
        merged = {
            k: v for k, v in merged.items()
            if str(k).strip().lower() not in PROFILE_REASONING_KEYS or str(k).strip().lower() == "reasoning"
        }
    vendor_overrides = {
        k: v for k, v in merged.items()
        if str(k).strip().lower() in PROFILE_REASONING_KEYS and str(k).strip().lower() != "reasoning"
    }
    merge_extra_body_mapping(merged, projection_body)
    merge_extra_body_mapping(merged, projection_reasoning_extra)
    merge_extra_body_mapping(merged, vendor_overrides)
    return merged
