"""Xiaomi MiMo provider profile."""

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

_OFF_EFFORTS = frozenset({"none", "false", "disabled"})


def _is_v26_thinking_model(model: str | None) -> bool:
    """True for the documented MiMo V2.6 family after stripping a ``vendor/`` prefix."""
    bare = (model or "").strip().lower().rsplit("/", 1)[-1]
    return bare.startswith("mimo-v2.6")


def _thinking_turned_off(reasoning_config: dict[str, Any]) -> bool:
    """True when ``enabled`` is explicitly False or effort asks to disable thinking."""
    if reasoning_config.get("enabled") is False:
        return True
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    return effort in _OFF_EFFORTS


class XiaomiProfile(ProviderProfile):
    """Xiaomi MiMo — binary ``extra_body.thinking`` toggle for MiMo V2.6 models.

    Xiaomi's Chat Completions API (``api.xiaomimimo.com/v1``) documents a binary
    thinking switch (``extra_body={"thinking": {"type": "enabled" | "disabled"}}``,
    default on) for the MiMo V2.6 family (``mimo-v2.6-pro``, ``mimo-v2.6-flash``,
    ``mimo-v2.6-pro-ultraspeed``). Sending ``{"type": "disabled"}`` skips the
    reasoning pass (``reasoning_tokens`` -> 0).

    Xiaomi's Responses documentation states that reasoning intensity is not
    differentiated across effort levels, so this profile keeps graded
    ``reasoning_effort`` off the wire and emits only the binary switch. (Note:
    an earlier probe on ``mimo-v2.5`` returned HTTP 400 for top-level
    ``reasoning_effort``, whereas live probes on ``mimo-v2.6-pro`` reported in
    #150947 saw some undocumented effort values accepted without differentiated
    depth.) Unset (``reasoning_config is None``) leaves ``thinking`` omitted so
    the server default applies; retired/non-V2.6 models stay untouched.
    """

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        model: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not isinstance(reasoning_config, dict) or not _is_v26_thinking_model(model):
            return {}, {}
        kind = "disabled" if _thinking_turned_off(reasoning_config) else "enabled"
        return {"thinking": {"type": kind}}, {}


xiaomi = XiaomiProfile(
    name="xiaomi", aliases=("mimo", "xiaomi-mimo"), env_vars=("XIAOMI_API_KEY",),
    base_url="https://api.xiaomimimo.com/v1",
    supports_health_check=False,  # /v1/models returns 401 even with valid key
    supports_vision=True,  # mimo-v2-omni is vision-capable
    supports_vision_tool_messages=False,  # rejects list-type tool content (400 "text is not set")
)

register_provider(xiaomi)
