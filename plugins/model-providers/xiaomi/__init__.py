"""Xiaomi MiMo provider profile.

V2.6 thinking is a single switch. Chat Completions documents only
``thinking.type`` ``enabled`` | ``disabled`` (default on) for the v2.6 family;
the Responses API is explicit that every ``reasoning.effort`` other than
``none`` enables thinking at the same intensity. This profile therefore never
sends ``reasoning_effort``. Unset leaves the field off the wire so the server
default (on) applies.
"""

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile


def _thinking_capable(model: str | None) -> bool:
    """v2.6 family after stripping a ``vendor/`` prefix; retired ids stay field-free."""
    m = (model or "").strip().lower().rsplit("/", 1)[-1]
    return m.startswith("mimo-v2.6")


def _thinking_turned_off(reasoning_config: dict | None) -> bool:
    """``enabled: False`` or effort ``none`` / ``false`` / ``disabled``.

    UI/session surfaces report Off from the effort field even when ``enabled`` is
    missing or still True (#107238).
    """
    if not isinstance(reasoning_config, dict):
        return False
    if reasoning_config.get("enabled") is False:
        return True
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    return effort in {"none", "false", "disabled"}


class XiaomiProfile(ProviderProfile):
    """Xiaomi MiMo — extra_body.thinking on/off for V2.6; no graded effort."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if reasoning_config is None or not _thinking_capable(model):
            return {}, {}
        kind = "disabled" if _thinking_turned_off(reasoning_config) else "enabled"
        return {"thinking": {"type": kind}}, {}


xiaomi = XiaomiProfile(
    name="xiaomi", aliases=("mimo", "xiaomi-mimo"), env_vars=("XIAOMI_API_KEY",),
    base_url="https://api.xiaomimimo.com/v1",
    supports_health_check=False,  # /v1/models returns 401 even with valid key
    supports_vision=True,  # mimo-v2-omni is vision-capable
    supports_vision_tool_messages=False,  # rejects list-type tool content (400 "text is not set")
    # ``()`` = no reasoning control in ``hermes model`` (MiMo has no levels); None = generic ladder.
    setup_reasoning_efforts=lambda model: () if _thinking_capable(model) else None,
)

register_provider(xiaomi)
