"""Upstage Solar provider profile: top-level ``reasoning_effort`` (low|medium|high|xhigh|max).

Solar's server default is ``minimal`` (reasoning off) — wrong for agentic work —
so an unset reasoning_config defaults reasoning ON at ``medium``, matching the
"medium (default)" the /reasoning panel shows. Explicit settings always win.
"""

import re
from typing import Any

from agent.reasoning_effort import EFFORT_LADDER, SOLAR_EFFORTS, clamp_effort
from providers import register_provider
from providers.base import ProviderProfile

# Deny-list on purpose: new Solar models are assumed reasoning-capable; only these known
# non-reasoning families ignore reasoning_effort. ``solar-mini`` covers its dated ids
# (solar-mini-250422) but not later mini generations (solar-mini4), which do reason.
_NON_REASONING_MODEL_RE = re.compile(r"solar-mini(?:[-:.@]|$)|syn-pro")


class UpstageProfile(ProviderProfile):
    """Upstage Solar — top-level ``reasoning_effort`` control (no reasoning_content echo needed)."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        m = (model or "").strip().lower()
        if _NON_REASONING_MODEL_RE.search(m):
            return {}, {}
        if not reasoning_config or not isinstance(reasoning_config, dict):
            return {}, {"reasoning_effort": "medium"}  # unset -> reasoning ON for agents
        if reasoning_config.get("enabled") is False:
            return {}, {}  # explicitly disabled -> Solar's own default (minimal = off)
        # Solar defaults to minimal. Omit it and clamp other named efforts to the
        # supported levels, including xhigh and max.
        effort = (reasoning_config.get("effort") or "").strip().lower()
        if not effort:
            return {}, {"reasoning_effort": "medium"}
        if effort == "minimal":
            return {}, {}
        mapped = clamp_effort(effort, SOLAR_EFFORTS)
        if mapped not in SOLAR_EFFORTS:
            # Keep the legacy high fallback for unknown names (#62650).
            mapped = "high" if effort not in EFFORT_LADDER else None
        return {}, {"reasoning_effort": mapped} if mapped else {}


upstage = UpstageProfile(
    name="upstage", aliases=("solar",), display_name="Upstage Solar", description="Upstage (Solar API)",
    signup_url="https://console.upstage.ai/api-keys", env_vars=("UPSTAGE_API_KEY", "UPSTAGE_BASE_URL"),
    base_url="https://api.upstage.ai/v1", auth_type="api_key",
    # Auxiliary tasks use the main model. Setup uses models.dev results when
    # available. Solar Pro 4 replaces Solar Pro 3 in the fallback catalog.
    fallback_models=("solar-pro4",),
)

register_provider(upstage)
