"""Qwen Plus subscription provider profile (current Qwen CLI login, #156945)."""
from hermes_cli.auth_constants import QWEN_SUBSCRIPTION_BASE_URL
from providers import register_provider
from providers.base import ProviderProfile

# Verified against the live subscription endpoint (/compatible-mode/v1/models).
_SUBSCRIPTION_MODELS = ("qwen4-max", "qwen3.8-max", "qwen3.8-flash")


def _picker_catalog(force_refresh: bool):
    """The account's live ``/models`` catalog; the CLI's cached ids when the probe fails.

    None when signed out or nothing is cached: the generic profile path then serves
    ``fallback_models``. Credential lookup and token refresh stay with the auth module.
    """
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_qwen_subscription import (
        qwen_subscription_cached_models,
        resolve_qwen_subscription_runtime_credentials,
    )
    try:
        creds = resolve_qwen_subscription_runtime_credentials(force_refresh=force_refresh)
    except AuthError:
        return qwen_subscription_cached_models() or None
    import httpx
    try:
        resp = httpx.get(
            str(creds["base_url"]).rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {creds['api_key']}", "User-Agent": "HermesAgent/1.0"},
            timeout=8.0,
        )
        resp.raise_for_status()
        entries = resp.json().get("data")
        ids = [m["id"].strip() for m in entries
               if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"].strip()]
    except (httpx.HTTPError, ValueError):
        return qwen_subscription_cached_models() or None
    return ids or qwen_subscription_cached_models() or None


class QwenSubscriptionProfile(ProviderProfile):
    """Qwen Plus subscription — runtime credential self-heal on the error path."""

    def refresh_runtime_credentials(self, *, reason: str):
        """Re-mint the CLI subscription token on ``unauthorized`` (401), ``stale``
        (a non-auth error read as a stale credential) or ``auxiliary_unauthorized``.
        None = the refresh failed; the caller then surfaces the sign-in card.
        """
        from hermes_cli.auth_constants import AuthError
        from hermes_cli.auth_qwen_subscription import resolve_qwen_subscription_runtime_credentials
        try:
            creds = resolve_qwen_subscription_runtime_credentials(force_refresh=True)
        except AuthError:
            return None
        token = str(creds.get("api_key") or "")
        if not token:
            return None
        return token, str(creds.get("base_url") or "") or None

    def credential_refresh_notice(self, *, reason: str) -> str:
        return "Qwen Plus sign-in renewed from the Qwen CLI login. Retrying request..."


qwen_subscription = QwenSubscriptionProfile(
    name="qwen-subscription",
    aliases=("qwen-plus", "qwen-sub", "qwen-cli-subscription"),
    display_name="Qwen Plus (Qwen CLI login)",
    description="Qwen Plus subscription via the Qwen Code CLI login (auth.qwen.ai)",
    signup_url="https://chat.qwen.ai",
    base_url=QWEN_SUBSCRIPTION_BASE_URL,
    auth_type="oauth_external",
    fallback_models=_SUBSCRIPTION_MODELS,
    static_models=_SUBSCRIPTION_MODELS,
    picker_catalog=_picker_catalog,
    catalog_credential_files=("~/.qwen/subscription_credentials.json",),
)

register_provider(qwen_subscription)
