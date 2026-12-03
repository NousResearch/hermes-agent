"""Jalapeno Cloud provider profile.

OpenAI-compatible API with thinking toggled through
``extra_body.chat_template_kwargs.thinking`` (bool). Hermes must not send
``reasoning_effort`` — the host does not document that field
(models.dev ``providers/jalapeno``, Dify ``_prepare_model_parameters``,
OpenClaw ``applyJalapenoThinking``).
"""

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

_DISABLE_EFFORTS = frozenset({"none", "false", "disabled", "off"})


class JalapenoProfile(ProviderProfile):
    """Jalapeno Cloud — chat_template_kwargs.thinking on/off only."""

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        model: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        enabled = True
        if isinstance(reasoning_config, dict):
            if reasoning_config.get("enabled") is False:
                enabled = False
            else:
                effort = str(reasoning_config.get("effort") or "").strip().lower()
                if effort in _DISABLE_EFFORTS:
                    enabled = False
        return {"chat_template_kwargs": {"thinking": enabled}}, {}


jalapeno = JalapenoProfile(
    name="jalapeno",
    aliases=("jalapenocloud", "jalapeno-cloud"),
    display_name="Jalapeno Cloud",
    description="Jalapeno Cloud — OpenAI-compatible multi-model API",
    signup_url="https://www.jalapeno-cloud.ai/",
    env_vars=("JALAPENO_API_KEY", "JALAPENO_CLOUD_API_KEY", "JALAPENO_BASE_URL"),
    base_url="https://api.jalapeno-cloud.ai/v1",
    auth_type="api_key",
    default_aux_model="DeepSeek-V4-Flash",
    fallback_models=(
        "DeepSeek-V4-Pro",
        "DeepSeek-V4-Flash",
        "GLM-5.2",
        "GLM-5.1",
        "Kimi-K3",
        "Kimi-K2.5",
        "MiniMax-M3",
        "Qwen3.5-122B-A10B",
        "Qwen3.5-27B",
    ),
)

register_provider(jalapeno)
