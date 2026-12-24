"""Mistral AI provider profile.

Mistral takes ONE top-level ``reasoning_effort`` and answers HTTP 400 to any level the
requested model does not implement — and the accepted set differs per family (``none`` 400s
on ``mistral-large``, ``medium`` 400s on ``mistral-small``). This profile therefore declares
each family's real vocabulary instead of forwarding Hermes' ladder verbatim. Model listing
is the base class' live ``GET {base_url}/models`` call: new Mistral ids appear without an
edit here, and the only hardcoded ids are the offline picker fallbacks.
"""

from typing import Any

from agent.reasoning_effort import clamp_effort, requested_effort
from providers import register_provider
from providers.base import ProviderProfile

# Live-verified per-family vocabularies (Nov 2026). ``mistral_supported_efforts`` returns
# None for a family that takes no effort field at all.
_LARGE_EFFORTS: tuple[str, ...] = ("medium", "high")
_MEDIUM_SMALL_EFFORTS: tuple[str, ...] = ("none", "high")
_GLM_EFFORTS: tuple[str, ...] = ("low", "high", "max")
# Mistral 5 Flash / Nano: low/high/max, default high.
_MISTRAL5_EFFORTS: tuple[str, ...] = ("low", "high", "max")
# GLM and Mistral 5 top out at ``max``; the nearest-weaker clamp has no ``xhigh`` rung and
# would silently demote an explicitly top-tier request to ``high``.
_MAX_OVERRIDES: dict[str, str] = {"xhigh": "max"}
_DEEPSEEK_EFFORTS: tuple[str, ...] = ("none", "low", "high")

# Families with no reasoning knob: sending the field at all is an HTTP 400.
_NON_REASONING_PREFIXES: tuple[str, ...] = (
    "ministral", "codestral", "devstral", "voxtral", "pixtral", "mistral-ocr", "mistral-embed",
    "open-mistral", "open-mixtral", "mistral-moderation", "mistral-saba", "mistral-tiny",
)
# ``mistral-medium`` / ``mistral-small`` and their reasoning-first aliases, which are served
# by the same models and accept the same levels.
_MEDIUM_SMALL_PREFIXES: tuple[str, ...] = (
    "mistral-medium", "mistral-small", "magistral", "mistral-vibe-cli",
)
# Mistral 5 Flash / Nano and their dated ``-5-0-`` aliases.
_MISTRAL5_PREFIXES: tuple[str, ...] = ("mistral-5-",)


def mistral_supported_efforts(model: str | None) -> tuple[str, ...] | None:
    """Effort levels *model* accepts on api.mistral.ai, or None when it takes no effort field.

    Mistral validates per family, so an unknown id gets the medium/small-shaped
    ``none``/``high`` pair: it is the set most of the catalog speaks and both ends of it are
    always valid. A ``vendor/`` prefix is stripped and the id lowercased first, so an
    aggregator-style id is classified the same as the bare one.
    """
    m = (model or "").strip().lower().rsplit("/", 1)[-1]
    if m.startswith(_NON_REASONING_PREFIXES):
        return None
    if "glm" in m:
        return _GLM_EFFORTS
    if "deepseek" in m:
        return _DEEPSEEK_EFFORTS
    if m == "mistral-large-latest" or m.startswith("mistral-large-4"):
        return _LARGE_EFFORTS
    if m.startswith(_MISTRAL5_PREFIXES):
        return _MISTRAL5_EFFORTS
    if m.startswith(_MEDIUM_SMALL_PREFIXES):
        return _MEDIUM_SMALL_EFFORTS
    if m.startswith("mistral-large"):  # dated ids (mistral-large-2407, -2411): no effort field
        return None
    return _MEDIUM_SMALL_EFFORTS


class MistralProfile(ProviderProfile):
    """Mistral AI direct API — one top-level ``reasoning_effort``, validated per family."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Map Hermes reasoning controls onto Mistral's top-level ``reasoning_effort``.

        Nothing requested, an unset effort or a model with no knob omits the field (the
        server default applies). An explicit disable sends the family's own ``none`` when it
        has one, else its weakest level — ``none`` is an HTTP 400 on ``mistral-large``.
        Everything else is clamped onto the family's declared set, never upward.
        """
        supported = mistral_supported_efforts(model)
        if supported is None or not isinstance(reasoning_config, dict):
            return {}, {}
        disabled = reasoning_config.get("enabled") is False
        effort = requested_effort(reasoning_config)
        if not disabled and effort is None:
            return {}, {}
        if disabled or effort == "none":
            return {}, {"reasoning_effort": "none" if "none" in supported else supported[0]}
        # The overrides only map xhigh → max, a level just the max-top families give, so
        # they are inert for every other family (an unmapped request falls through to the
        # normal clamp).
        clamped = clamp_effort(effort, supported, _MAX_OVERRIDES)
        return ({}, {"reasoning_effort": clamped}) if clamped in supported else ({}, {})

    def default_reasoning_config(self, model: str | None = None) -> dict | None:
        """None: with nothing configured, Mistral's own server default applies."""
        return None


mistral = MistralProfile(
    name="mistral", aliases=("mistralai", "mistral-ai"), display_name="Mistral AI",
    description="Mistral AI direct API (Large, Medium, Small, Codestral, plus hosted GLM and DeepSeek)",
    signup_url="https://console.mistral.ai/",
    env_vars=("MISTRAL_API_KEY", "MISTRAL_BASE_URL"), base_url="https://api.mistral.ai/v1",
    auth_type="api_key", default_aux_model="mistral-small-latest",
    # Offline picker floor only: live model listing stays the base class' GET /v1/models.
    fallback_models=(
        "mistral-large-latest", "mistral-medium-latest", "mistral-small-latest",
        "mistral-5-flash", "mistral-5-nano", "codestral-latest",
        "deepseek-v4-1-flash-1017", "zai-glm-5-3",
    ),
)

register_provider(mistral)
