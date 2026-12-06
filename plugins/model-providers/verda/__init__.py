"""Verda Inference provider profile."""

from typing import Any

from agent.reasoning_effort import KIMI_K3_EFFORTS, clamp_effort, requested_effort
from providers import register_provider
from providers.base import ProviderProfile


KIMI = "kimi-k3-1-pro"
DEEPSEEK = "deepseek-4-1-flash-1017"


class VerdaProfile(ProviderProfile):
    """Map Hermes reasoning controls to Verda's top-level reasoning_effort."""

    def supported_reasoning_efforts(
        self, model: str | None
    ) -> tuple[str, ...] | None:
        if model in (KIMI, DEEPSEEK):
            return ("none", "low", "high", "max")
        return None

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        model: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        supported = self.supported_reasoning_efforts(model)
        if supported is None or not isinstance(reasoning_config, dict):
            return {}, {}

        if (
            reasoning_config.get("enabled") is False
            or reasoning_config.get("effort") == "none"
        ):
            return {}, {"reasoning_effort": "none"}

        effort = requested_effort(reasoning_config)
        if effort is None:
            return {}, {}

        # Both models use the existing Kimi low/high/max clamp for active
        # reasoning. Handle "none" separately so "minimal" still maps to "low".
        clamped = clamp_effort(effort, KIMI_K3_EFFORTS)
        if clamped not in supported:
            return {}, {}

        return {}, {"reasoning_effort": clamped}


verda = VerdaProfile(
    name="verda",
    display_name="Verda Inference",
    description="Verda — OpenAI-compatible inference API",
    signup_url="https://docs.verda.com/inference/quickstart/",
    env_vars=("VERDA_INFERENCE_API_KEY",),
    base_url="https://inference.verda.com/v1",
    auth_type="api_key",
    default_aux_model=KIMI,
    fallback_models=(KIMI, DEEPSEEK),
    model_capabilities={
        KIMI: {
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_tools": True,
            "context_window": 1_048_576,
        },
        DEEPSEEK: {
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_tools": True,
            "context_window": 1_048_576,
        },
    },
)

register_provider(verda)