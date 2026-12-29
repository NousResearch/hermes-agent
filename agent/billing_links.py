"""Provider-agnostic billing/credit recovery links for billing-classified failures.

Detection lives in :mod:`agent.error_classifier` (``FailoverReason.billing``); the
:class:`BillingBlock` rides the turn result and the gateway ``message.complete`` event
so every surface renders one structured signal instead of re-parsing error text.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

from agent.anthropic_endpoints import _is_kimi_coding_endpoint, _requires_bearer_auth
from utils import base_url_host_matches, base_url_hostname


@dataclass
class BillingBlock:
    """Structured billing-wall descriptor shared across every surface. ``is_nous`` is the routing bit:
    Nous has an in-app billing surface (Settings → Billing, ``/billing topup``) preferred over ``billing_url``;
    third-party providers have none, so ``billing_url`` is the deep link needed."""

    provider: str
    provider_label: str
    model: str
    billing_url: Optional[str]
    is_nous: bool
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _Provider:
    label: str
    url: str
    slugs: tuple[str, ...]
    hosts: tuple[str, ...] = ()


# Single source of truth: slug(s) + base_url host(s) → curated "add credits" page.
# Hosts back the OpenAI-compatible fallback where the slug is a generic bucket but
# base_url reveals the real upstream. Unknown providers get a readable label, no URL.
_PROVIDERS: tuple[_Provider, ...] = (
    _Provider("OpenAI", "https://platform.openai.com/settings/organization/billing", ("openai",), ("api.openai.com",)),
    _Provider("Anthropic", "https://console.anthropic.com/settings/billing", ("anthropic",), ("api.anthropic.com",)),
    _Provider("OpenRouter", "https://openrouter.ai/settings/credits", ("openrouter",), ("openrouter.ai",)),
    _Provider("xAI", "https://console.x.ai/team/default/billing", ("xai", "xai-oauth"), ("api.x.ai",)),
    _Provider("DeepSeek", "https://platform.deepseek.com/top_up", ("deepseek",), ("api.deepseek.com",)),
    _Provider("Groq", "https://console.groq.com/settings/billing", ("groq",), ("api.groq.com",)),
    _Provider("Mistral", "https://console.mistral.ai/billing", ("mistral",), ("api.mistral.ai",)),
    _Provider("Together AI", "https://api.together.ai/settings/billing", ("together",), ("api.together.ai", "api.together.xyz")),
    _Provider("Fireworks AI", "https://fireworks.ai/account/billing", ("fireworks",), ("fireworks.ai",)),
    _Provider("Perplexity", "https://www.perplexity.ai/settings/api", ("perplexity",), ("perplexity.ai",)),
    _Provider("Google AI Ultra plan", "https://ai.dev/ultra", ("google-ai-ultra", "google-account")),
    _Provider("Google AI", "https://aistudio.google.com/app/billing", ("google", "gemini"), ("generativelanguage.googleapis.com",)),
    _Provider("Cohere", "https://dashboard.cohere.com/billing", ("cohere",)),
    _Provider("Moonshot AI", "https://platform.moonshot.ai/console/pay", ("moonshot",)),
    _Provider("NVIDIA", "https://build.nvidia.com/settings/billing", ("nvidia",)),
)

_BY_SLUG: dict[str, _Provider] = {slug: p for p in _PROVIDERS for slug in p.slugs}

# A request sent on Anthropic's native OAuth wire is billed on the Claude subscription, so its
# recovery page is the subscription's usage settings, not the Console billing page API keys use.
_CLAUDE_SUBSCRIPTION_URL = "https://claude.ai/settings/usage"

# Anthropic answers a Console API key sent as an OAuth token with its Console credit error even
# when the key has credit: the Claude Code lane does not draw on it (#133856), so a top-up can't help.
ANTHROPIC_OAUTH_MISREAD_HINT = (
    "This key was sent as an OAuth token. If it is a Console API key, Hermes misread it and adding "
    "credit will not fix this: https://github.com/NousResearch/hermes-agent/issues/133856"
)


def is_claude_route(provider: str, base_url: Any) -> bool:
    """The routes whose sign-in bills a Claude subscription: the ``anthropic`` provider, or a custom slug
    pointed at api.anthropic.com. Gates ``oauth``, which also arrives True for other providers."""
    return (provider or "").strip().lower() == "anthropic" or base_url_hostname(str(base_url or "")) == "api.anthropic.com"


def bills_claude_subscription(agent: Any, base_url: Any) -> bool:
    """The failed request went out as a Claude sign-in. ``_auth_style`` sends Kimi and Bearer-auth hosts
    (MiniMax & co.) their own way before it looks at the token, so those never bill a subscription."""
    return (
        getattr(agent, "_is_anthropic_oauth", False) is True
        and not _is_kimi_coding_endpoint(base_url) and not _requires_bearer_auth(base_url)
    )


def is_console_credit_wall(classified: Any) -> bool:
    """The error carries Anthropic's Console (API-credit) wording. On a sign-in that may be a Console key
    misread as OAuth, though a genuine OAuth login has been seen getting it too."""
    return "credit balance is too low" in str(getattr(classified, "message", "") or "").lower()


def is_nous_inference_route(provider: str, base_url: str) -> bool:
    """True when the failing route is the Nous-managed inference gateway."""
    return (provider or "").strip().lower() == "nous" or base_url_host_matches(str(base_url or ""), "inference-api.nousresearch.com")


def _nous_billing_url() -> Optional[str]:
    """Best-effort Nous portal billing URL (text-surface fallback; Nous prefers the in-app flow)."""
    try:
        from hermes_cli.nous_account import nous_portal_billing_url
        return nous_portal_billing_url(None)
    except Exception:
        return "https://portal.nousresearch.com/billing"


def _resolve_provider_link(slug: str, base_url: str) -> tuple[str, Optional[str]]:
    """Resolve ``(label, url)``: exact slug → base_url host → readable-label fallback."""
    base = str(base_url or "")
    hit = _BY_SLUG.get(slug) or next(
        (p for p in _PROVIDERS if any(base_url_host_matches(base, host) for host in p.hosts)), None
    )
    if hit:
        return hit.label, hit.url
    return slug.replace("_", " ").replace("-", " ").strip().title() or "your provider", None


def build_billing_block(
    *, provider: str, base_url: str, model: str, message: str = "", oauth: bool = False,
) -> BillingBlock:
    """Billing descriptor for a billing-classified failure; ``message`` (agent-loop guidance) passes through unchanged.
    ``oauth``: the request went out on Anthropic's native OAuth wire (billed on the Claude subscription), under any slug."""
    slug = (provider or "").strip().lower()
    model = (model or "").strip()
    if is_nous_inference_route(slug, base_url):
        return BillingBlock(slug or "nous", "Nous Portal", model, _nous_billing_url(), True, message or "")
    label, url = _resolve_provider_link(slug, base_url)
    if oauth:
        url = _CLAUDE_SUBSCRIPTION_URL
    return BillingBlock(slug, label, model, url, False, message or "")


def format_provider_billing_guidance(*, provider: str, base_url: str, model: str) -> str:
    """Actionable text guidance for a third-party billing/entitlement failure."""
    slug = (provider or "").strip().lower()
    model_label = (model or "").strip() or "the selected model"
    if slug in ("google-ai-ultra", "google-account"):
        return "\n".join([
            f"A Google AI Ultra plan is required to use {model_label} with your Google Account.",
            "Upgrade at https://ai.dev/ultra, or switch to a Gemini API key or another provider with "
            "/model <model> --provider <provider>.",
        ])
    link = build_billing_block(provider=provider, base_url=base_url, model=model)
    provider_label = link.provider_label or (provider or "").strip() or "the selected provider"
    return "\n".join([
        f"{provider_label} reported that billing, credits, or account entitlement is exhausted for {model_label}.",
        "Add credits or update billing with that provider, then retry.",
        *([f"{provider_label} billing: {link.billing_url}"] if link.billing_url else []),
        "You can switch providers temporarily with /model <model> --provider <provider>.",
    ])
