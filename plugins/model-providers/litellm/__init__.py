"""LiteLLM Proxy provider profile: self-hosted OpenAI-compatible gateway.

LiteLLM Proxy (github.com/BerriAI/litellm) fronts any mix of upstream providers
behind one OpenAI-compatible ``/v1`` wire and issues virtual keys with
server-side spend tracking. ``fetch_account_usage`` surfaces a key's spend
against its budget for ``/usage`` via the proxy's ``/key/info`` route. The
spend routes live at the proxy root (not under ``/v1``), so a trailing
``/v1`` on the configured base_url is stripped for them.
"""

from datetime import UTC, datetime

from agent.reasoning_effort import OPENAI_COMPAT_WIRE_EFFORTS, clamp_effort
from providers import register_provider
from providers.base import ProviderProfile


class LiteLLMProxyProfile(ProviderProfile):
    """LiteLLM Proxy — per-key budget/spend tracking for /usage."""

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...]:
        # Passthrough relay: the upstream model owns the real vocabulary; the
        # OpenAI-compat wire set is the honest ceiling (mirrors the custom profile).
        return OPENAI_COMPAT_WIRE_EFFORTS

    def default_reasoning_config(self, model: str | None = None) -> dict | None:
        # Unset agent.reasoning_effort -> "medium", as on the custom profile: a
        # hosted reasoning model's own default can be its ceiling.
        return {"enabled": True, "effort": "medium"}

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context
    ) -> tuple[dict, dict]:
        # Same contract as the custom profile: graded efforts clamp to the
        # OpenAI-compat wire, disabled/none emits top-level "none". LiteLLM
        # forwards reasoning_effort to the upstream verbatim.
        if reasoning_config and isinstance(reasoning_config, dict):
            effort = (reasoning_config.get("effort") or "").strip().lower()
            if effort == "none" or reasoning_config.get("enabled", True) is False:
                return {}, {"reasoning_effort": "none"}
            if effort:
                return {}, {"reasoning_effort": clamp_effort(effort, OPENAI_COMPAT_WIRE_EFFORTS)}
        return {}, {}

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        """base_url is user-configured (self-hosted proxy); fetch only if set."""
        if not (base_url or self.base_url):
            return None
        return super().fetch_models(api_key=api_key, base_url=base_url, timeout=timeout)

    @staticmethod
    def _proxy_root(base_url: str | None) -> str:
        """/key/info and the other spend routes live at the proxy root, not /v1."""
        return str(base_url or "").strip().rstrip("/").removesuffix("/v1")

    def fetch_account_usage(self, *, base_url: str | None = None, api_key: str | None = None):
        """Key spend/budget for /usage via the proxy's ``/key/info`` route.

        ``info.spend`` is the current budget period's spend. ``max_budget`` is
        null on keys without a budget: report the totals only — a percent gauge
        would be meaningless. May raise; core catches and keeps /usage empty.
        """
        import httpx

        from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
        from hermes_cli.runtime_provider import resolve_runtime_provider

        runtime = resolve_runtime_provider(requested=self.name, explicit_base_url=base_url, explicit_api_key=api_key)
        token = str(runtime.get("api_key", "") or "").strip()
        root = self._proxy_root(runtime.get("base_url"))
        if not token or not root:
            return None
        with httpx.Client(timeout=10.0) as client:
            response = client.get(
                f"{root}/key/info",
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            )
            response.raise_for_status()
        info = (response.json() or {}).get("info") or {}
        spend = float(info.get("spend") or 0.0)
        details = [f"Total spend: ${float(info.get('total_spend') or 0.0):.2f}"]
        status = str(info.get("status") or "").strip()
        if status and status != "active":
            details.append(f"Key status: {status}")
        windows: list[AccountUsageWindow] = []
        # A non-numeric max_budget raises and fails the fetch open (core keeps
        # /usage empty) — same contract as the spend reads above.
        budget = float(info.get("max_budget") or 0.0)
        if budget > 0:
            reset_raw = str(info.get("budget_reset_at") or "").replace("Z", "+00:00")
            reset_at = datetime.fromisoformat(reset_raw) if reset_raw else None
            parts = [f"${spend:.2f} of ${budget:.2f} spent", f"${max(0.0, budget - spend):.2f} remaining"]
            duration = str(info.get("budget_duration") or "").strip()
            if duration:
                parts.append(f"{duration} budget")
            windows.append(
                AccountUsageWindow(
                    label="Key budget",
                    used_percent=min(100.0, spend / budget * 100.0),
                    reset_at=reset_at,
                    detail=" • ".join(parts),
                )
            )
        return AccountUsageSnapshot(
            provider=self.name,
            source="litellm_key_info",
            fetched_at=datetime.now(UTC),
            windows=tuple(windows),
            details=tuple(details),
        )


litellm = LiteLLMProxyProfile(
    name="litellm",
    aliases=("litellm-proxy", "litellm_proxy"),
    display_name="LiteLLM Proxy",
    description="Self-hosted LiteLLM proxy gateway (OpenAI-compatible /v1 over any provider mix)",
    signup_url="https://docs.litellm.ai/",
    # Final *_BASE_URL entry = the user's base-URL override (self-hosted endpoint).
    env_vars=("LITELLM_API_KEY", "LITELLM_BASE_URL"),
    base_url="",  # Self-hosted: endpoint is per-deployment, e.g. http://llm.internal:4000/v1
)

register_provider(litellm)
