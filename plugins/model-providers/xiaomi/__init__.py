"""Xiaomi MiMo provider profile."""

from typing import Any

from agent.reasoning_effort import thinking_turned_off
from providers import register_provider
from providers.base import ProviderProfile

# Chat Completions documents one thinking control, ``thinking.type`` (enabled/disabled), for these
# models only, and no levels: https://mimo.mi.com/docs/en-US/api/chat/openai-api-post
_THINKING_MODELS = frozenset({"mimo-v2.6-pro", "mimo-v2.6-flash", "mimo-v2.6-pro-ultraspeed"})


class XiaomiProfile(ProviderProfile):
    """Xiaomi MiMo: the thinking setting is an on/off switch; unset leaves the server default (on)."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if reasoning_config is None or (model or "").strip().lower() not in _THINKING_MODELS:
            return {}, {}
        return {"thinking": {"type": "disabled" if thinking_turned_off(reasoning_config) else "enabled"}}, {}


xiaomi = XiaomiProfile(
    name="xiaomi", aliases=("mimo", "xiaomi-mimo"), env_vars=("XIAOMI_API_KEY",),
    base_url="https://api.xiaomimimo.com/v1",
    supports_health_check=False,  # /v1/models returns 401 even with valid key
    supports_vision=True,  # mimo-v2-omni is vision-capable
    supports_vision_tool_messages=False,  # rejects list-type tool content (400 "text is not set")
)

register_provider(xiaomi)
