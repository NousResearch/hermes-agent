"""MiniMax provider profiles (international, China, OAuth).

Default routes use anthropic_messages (base URLs end in /anthropic). Users can
opt MiniMax-M3 / M4 / M3.1-Flash into the OpenAI-compatible https://api.minimax.io/v1 route,
which needs MiniMax-specific reasoning controls in extra_body.
"""

from typing import Any
from urllib.parse import urlparse

from providers import register_provider
from providers.base import ProviderProfile


def _is_minimax_global_openai_base_url(base_url: str | None) -> bool:
    parsed = urlparse(str(base_url or "").strip())
    return (parsed.hostname or "").lower() == "api.minimax.io" and parsed.path.rstrip("/").lower() == "/v1"


def _minimax_oauth_picker_catalog(force_refresh: bool = False) -> list[str] | None:
    """Live model catalog for the MiniMax OAuth provider.

    The OAuth endpoint publishes the account's own model list at
    ``{inference_base_url}/v1/models`` (Anthropic Messages shape: ``data[].id``). Without this
    hook the picker could only ever render the curated static list, so a model MiniMax
    released after the last catalog edit stayed invisible even though the account could serve
    it — the picker asked nobody, it replayed a hardcoded list.

    Returns ``None`` when no credential is available or the endpoint is unreachable, so the
    caller falls through to the curated list instead of showing an empty catalog.
    """
    try:
        from hermes_cli.auth_minimax import resolve_minimax_oauth_runtime_credentials
        creds = resolve_minimax_oauth_runtime_credentials()
    except Exception:
        return None
    token = creds.get("api_key")
    base_url = str(creds.get("base_url") or "").strip()
    if not token or not base_url:
        return None

    try:
        import httpx
        response = httpx.get(
            base_url.rstrip("/") + "/v1/models",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            timeout=5.0,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return None

    ids: list[str] = []
    for entry in (payload.get("data") or []) if isinstance(payload, dict) else []:
        model_id = str((entry or {}).get("id") or "").strip()
        if model_id and model_id not in ids:
            ids.append(model_id)
    return ids or None


class MiniMaxProfile(ProviderProfile):
    """MiniMax — M3 OpenAI-compatible reasoning controls."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None,
        base_url: str | None = None, **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """M3 on api.minimax.io/v1 keeps thinking inline unless ``reasoning_split``
        is sent; effort levels only select adaptive vs disabled ``thinking``."""
        name = str(model or "").strip().lower().removeprefix("minimax/")
        if not _is_minimax_global_openai_base_url(base_url) or name not in {"minimax-m3", "minimax-m4", "minimax-m3.1-flash"}:
            return {}, {}
        extra_body: dict[str, Any] = {"reasoning_split": True}
        # M4 and M3.1-Flash always think and 400 on ``disabled``.
        if name == "minimax-m3" and isinstance(reasoning_config, dict) and reasoning_config.get("enabled") is False:
            extra_body["thinking"] = {"type": "disabled"}
        elif reasoning_config is not None:
            extra_body["thinking"] = {"type": "adaptive"}
        return extra_body, {}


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
    picker_catalog=_minimax_oauth_picker_catalog,
)

register_provider(minimax)
register_provider(minimax_cn)
register_provider(minimax_oauth)
