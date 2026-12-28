"""Vercel AI Gateway provider profile: attribution headers + reasoning passthrough."""

from typing import Any, Callable

from providers import register_provider
from providers.base import ProviderProfile


class VercelAIGatewayProfile(ProviderProfile):
    """Vercel AI Gateway — attribution headers + reasoning passthrough."""

    def fetch_account_usage(self, *, base_url: str | None = None,
                            api_key: str | Callable[[], str] | None = None):
        """Token Pass windows for /usage via ``GET /v1/credits``.

        ``token_pass`` carries the monthly grant (``granted``, read against ``total_used``), its
        reset, and the fixed 5-hour window (``limit`` = 20% of the monthly grant per the REST API
        docs). ``token_pass.remaining`` is not read: it carries an offset against ``total_used``
        and can disagree with the percentage the Token Pass dashboard shows.
        """
        from datetime import datetime, timezone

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
            response = client.get("https://ai-gateway.vercel.sh/v1/credits",
                                  headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
            response.raise_for_status()
        body = response.json() or {}
        token_pass = body.get("token_pass")
        if not isinstance(token_pass, dict):
            return None

        def _num(value):
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        def _reset(value):
            text = str(value or "").strip().replace("Z", "+00:00")
            if not text:
                return None
            try:
                parsed = datetime.fromisoformat(text)
            except ValueError:
                return None
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)

        window = token_pass.get("window") if isinstance(token_pass.get("window"), dict) else {}
        used, limit = _num(body.get("total_used")), _num(window.get("limit"))
        granted = _num(token_pass.get("granted")) or (limit * 5 if limit else None)
        windows, details = [], []
        if used is not None and granted:
            windows.append(AccountUsageWindow(label="Monthly",
                                              used_percent=min(100.0, max(0.0, used / granted * 100.0)),
                                              reset_at=_reset(token_pass.get("resets_at"))))
            details.append(f"Token Pass: ${used:.2f} of ${granted:.2f} used this cycle")
        window_used = _num(window.get("used"))
        if window_used is not None and limit:
            windows.append(AccountUsageWindow(label="5-hour window",
                                              used_percent=min(100.0, max(0.0, window_used / limit * 100.0)),
                                              reset_at=_reset(window.get("resets_at"))))
            details.append(f"5-hour window: ${window_used:.2f} of ${limit:.2f} used")
        if not windows:
            return None
        return AccountUsageSnapshot(provider=self.name, source="credits_api",
                                    fetched_at=datetime.now(timezone.utc),
                                    windows=tuple(windows), details=tuple(details))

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
