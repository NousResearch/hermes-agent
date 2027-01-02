"""MiniMax provider profiles (international, China, OAuth).

Default routes use anthropic_messages (base URLs end in /anthropic). Users can
opt MiniMax models into OpenAI-compatible /v1 routes. M4, M4-Highspeed and
M3.1-Flash accept top-level reasoning_effort; US hosting supports only M4 and
M4-Highspeed. Existing global split-thinking controls are preserved.
"""

from typing import Any
from urllib.parse import urlparse

from agent.reasoning_effort import clamp_effort
from providers import register_provider
from providers.base import ProviderProfile


_MINIMAX_ADAPTIVE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_MINIMAX_US_MODELS = {"minimax-m4", "minimax-m4-highspeed"}
_MINIMAX_ADAPTIVE_MODELS = _MINIMAX_US_MODELS | {"minimax-m3.1-flash"}
_MINIMAX_OPENAI_HOSTS = {"api.minimax.io", "api.minimaxi.com", "api.minimax.cn", "api-us.minimax.io"}
_MINIMAX_GLOBAL_SPLIT_MODELS = {"minimax-m3", "minimax-m4", "minimax-m3.1-flash"}


def _minimax_openai_host(base_url: str | None) -> str:
    parsed = urlparse(str(base_url or "").strip())
    host = (parsed.hostname or "").lower()
    return host if host in _MINIMAX_OPENAI_HOSTS and parsed.path.rstrip("/").lower() == "/v1" else ""


class MiniMaxProfile(ProviderProfile):
    """MiniMax OpenAI-compatible reasoning controls."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None,
        base_url: str | None = None, **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Shape reasoning controls for the known MiniMax Chat Completions routes."""
        name = str(model or "").strip().lower().removeprefix("minimax/")
        host = _minimax_openai_host(base_url)
        if not host or name not in _MINIMAX_ADAPTIVE_MODELS | {"minimax-m3"}:
            return {}, {}
        # US hosting documents only the M4 variants, not M3 or M3.1-Flash.
        if host == "api-us.minimax.io" and name not in _MINIMAX_US_MODELS:
            return {}, {}

        config = reasoning_config if isinstance(reasoning_config, dict) else {}
        disabled = config.get("enabled") is False
        extra_body: dict[str, Any] = {}
        top_level: dict[str, Any] = {}
        # Keep split-thinking controls only where the profile already used them.
        if host == "api.minimax.io" and name in _MINIMAX_GLOBAL_SPLIT_MODELS:
            extra_body["reasoning_split"] = True
            if name == "minimax-m3" and disabled:
                extra_body["thinking"] = {"type": "disabled"}
            elif reasoning_config is not None:
                extra_body["thinking"] = {"type": "adaptive"}

        # M4 variants and M3.1-Flash always think. Explicit disable requests use the
        # minimum supported effort, while unset config leaves the server default.
        if name in _MINIMAX_ADAPTIVE_MODELS:
            effort = "low" if disabled else str(config.get("effort") or "").strip().lower()
            clamped = clamp_effort(effort, _MINIMAX_ADAPTIVE_EFFORTS)
            if clamped in _MINIMAX_ADAPTIVE_EFFORTS:
                top_level["reasoning_effort"] = clamped
        return extra_body, top_level


minimax = MiniMaxProfile(
    name="minimax", aliases=("mini-max",), api_mode="anthropic_messages", env_vars=("MINIMAX_API_KEY",),
    base_url="https://api.minimax.io/anthropic", auth_type="api_key", default_aux_model="MiniMax-M3",
)

minimax_cn = MiniMaxProfile(
    name="minimax-cn", aliases=("minimax-china", "minimax_cn"), api_mode="anthropic_messages",
    env_vars=("MINIMAX_CN_API_KEY",), base_url="https://api.minimaxi.com/anthropic", auth_type="api_key",
    default_aux_model="MiniMax-M3",
)

minimax_oauth = MiniMaxProfile(
    name="minimax-oauth", aliases=("minimax_oauth", "minimax-portal", "minimax-global", "minimax-oauth-io"), api_mode="anthropic_messages",
    display_name="MiniMax (OAuth)", description="MiniMax via OAuth browser flow — no API key required",
    signup_url="https://api.minimax.io/",
    env_vars=(),  # OAuth — tokens in auth.json, not env
    base_url="https://api.minimax.io/anthropic", auth_type="oauth_external", default_aux_model="MiniMax-M2.7",
)

register_provider(minimax)
register_provider(minimax_cn)
register_provider(minimax_oauth)
