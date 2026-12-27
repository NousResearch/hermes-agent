"""Vercel AI Gateway provider profile: attribution headers, reasoning passthrough + Token Pass usage."""

import math
from datetime import UTC, datetime
from typing import Any, Callable

from providers import register_provider
from providers.base import ProviderProfile

# Literal endpoint, NOT the runtime base_url: anthropic_messages routing may strip its /v1 suffix.
_CREDITS_URL = "https://ai-gateway.vercel.sh/v1/credits"


def _number(value: Any) -> float | None:
    """Finite float from a JSON numeric string or number; missing/malformed is None."""
    try:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            number = float(value)
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            number = float(text)
        else:
            return None
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _timestamp(value: Any) -> datetime | None:
    """Timezone-aware datetime from an API ISO-8601 timestamp; empty or malformed is None."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _percent(used: float, total: float) -> float:
    """``used / total`` as a 0..100 percentage (``total`` must be positive)."""
    return max(0.0, min(100.0, used / total * 100.0))


class VercelAIGatewayProfile(ProviderProfile):
    """Vercel AI Gateway — attribution headers + reasoning passthrough."""

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | Callable[[], str] | None = None):
        """Token Pass windows + credit balance for /usage via ``/v1/credits``.

        Vercel answers numeric strings: ``balance`` (pay-as-you-go credits) and ``token_pass`` (granted /
        remaining / resets_at plus an optional 5-hour ``window`` with limit / used). Token Pass Plus sends
        ``window: null`` (monthly only); a credits-only account has no windows but a balance detail.
        """
        import httpx

        from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
        from hermes_cli.runtime_provider import resolve_runtime_provider

        if api_key is not None and not isinstance(api_key, str):
            return None
        runtime = resolve_runtime_provider(requested=self.name, explicit_base_url=base_url, explicit_api_key=api_key)
        resolved = runtime.get("api_key")
        token = resolved.strip() if isinstance(resolved, str) else ""
        if not token:
            return None
        with httpx.Client(timeout=10.0) as client:
            response = client.get(_CREDITS_URL,
                                  headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
            response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            payload = {}

        windows: list[AccountUsageWindow] = []
        token_pass = payload.get("token_pass")
        if isinstance(token_pass, dict):
            window = token_pass.get("window")
            if isinstance(window, dict):
                limit = _number(window.get("limit"))
                used = _number(window.get("used"))
                if limit is not None and limit > 0 and used is not None:
                    windows.append(AccountUsageWindow(
                        label="5-hour window", used_percent=_percent(used, limit),
                        reset_at=_timestamp(window.get("resets_at"))))
            granted = _number(token_pass.get("granted"))
            remaining = _number(token_pass.get("remaining"))
            if granted is not None and granted > 0 and remaining is not None:
                windows.append(AccountUsageWindow(
                    label="Monthly", used_percent=_percent(granted - remaining, granted),
                    reset_at=_timestamp(token_pass.get("resets_at"))))

        details: list[str] = []
        balance = _number(payload.get("balance"))
        if balance is not None and balance > 0:
            details.append(f"AI Gateway credits: ${balance:.2f}")
        return AccountUsageSnapshot(provider=self.name, source="vercel_credits_api",
                                    fetched_at=datetime.now(UTC), windows=tuple(windows),
                                    details=tuple(details))

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, supports_reasoning: bool = True, **ctx: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not supports_reasoning:
            return {}, {}
        reasoning = dict(reasoning_config) if reasoning_config is not None else {"enabled": True, "effort": "medium"}
        return {"reasoning": reasoning}, {}


vercel = VercelAIGatewayProfile(
    name="ai-gateway", aliases=("vercel", "vercel-ai-gateway", "ai_gateway", "aigateway"),
    env_vars=("AI_GATEWAY_API_KEY",), base_url="https://ai-gateway.vercel.sh/v1",
    default_headers={"HTTP-Referer": "https://hermes-agent.nousresearch.com", "X-Title": "Hermes Agent"},
    default_aux_model="google/gemini-3-flash",
)

register_provider(vercel)
