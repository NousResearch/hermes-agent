"""OpenAI data-residency hosts that may receive a fast ``service_tier``.

Regional support is published per region and per model, so ``*.api.openai.com`` is not a license:
au/jp/in serve "Standard pay-as-you-go only", ca/sg/kr/gb have no regional processing, and EU Fast
excludes GPT-6 Astra and GPT-6 Sol. Ultrafast needs no second table: only Ultrafast models get that
tier. GPT-6.2 adds EU Fast, but its Ultrafast tier remains US-only.
https://developers.openai.com/api/docs/guides/data-residency
https://developers.openai.com/api/docs/guides/fast-mode#is-fast-mode-compatible-with-data-residency-zero-data-retention-and-a-baa
"""

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

def provider_tier_gate(provider: Optional[str], *, bedrock: bool = True) -> Optional[Callable[..., Any]]:
    """The tier gate a provider owns in place of the first-party gates: ``(model, base_url, tier) -> overrides |
    None``, or None. Bedrock keeps its own capability matrix; a provider plugin declares
    ``ProviderProfile.service_tier_overrides``. ``tier=None`` asks for the provider's Fast tier (``priority``)."""
    from agent.bedrock_service_tiers import bedrock_fast_mode_overrides
    from hermes_cli.models import normalize_provider
    from providers import get_provider_profile

    if not provider:
        return None
    if normalize_provider(provider) == "bedrock":
        return bedrock_fast_mode_overrides if bedrock else None
    hook = getattr(get_provider_profile(provider), "service_tier_overrides", None)
    if not callable(hook):
        return None

    def gate(model_id: Optional[str], base_url: Optional[str], tier: Optional[str]) -> Optional[dict]:
        try:
            overrides = hook(str(model_id or ""), tier=tier or "priority", base_url=base_url)
        except Exception:  # health: allow BLE001 -- a plugin's tier lookup must never fail a turn build: unknown = no tier
            logger.debug("%s: service_tier_overrides failed", provider, exc_info=True)
            return None
        return dict(overrides) if overrides else None
    return gate


# Host -> documented Fast models; None = every model the global endpoint accepts.
_FAST_REGION_MODELS: dict[str, Optional[frozenset[str]]] = {
    "us.api.openai.com": None,
    "eu.api.openai.com": frozenset({"gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-luna"}),
}


def openai_tier_route(model_id: Optional[str], provider: Optional[str], base_url: Optional[str],
                      tier: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
    """The (provider, base_url) the OpenAI fast gate judges, for eligibility only (the runtime keeps its own).

    ``provider: openai`` runs as ``custom`` at OpenAI's own host (``expand_direct_api_alias``): for tiers that
    route is the direct OpenAI API, while its identity and credentials stay ``custom``. A documented regional
    host judges as the global endpoint; a proxy keeps its own host and is refused."""
    from hermes_cli.models import normalize_provider
    from hermes_cli.providers import is_official_openai_host

    if normalize_provider(provider) == "custom" and is_official_openai_host(str(base_url or "")):
        provider = "openai-api"
    if openai_fast_region_allows(base_url, model_id, tier):
        base_url = "https://api.openai.com"
    return provider, base_url


def openai_fast_region_allows(base_url: Optional[str], model_id: Optional[str], tier: Optional[str] = None) -> bool:
    """True when a regional OpenAI host documents fast tiers for this model."""
    from agent.model_metadata import strip_codex_context_variant_suffix
    from hermes_cli.models import _strip_vendor_prefix
    from utils import base_url_hostname

    host = base_url_hostname(str(base_url or ""))
    if host not in _FAST_REGION_MODELS:
        return False
    models = _FAST_REGION_MODELS[host]
    base = _strip_vendor_prefix(strip_codex_context_variant_suffix(str(model_id or ""))).split(":")[0]
    # GPT-6.2 Fast supports EU residency, but Ultrafast supports US residency only.
    if host == "eu.api.openai.com" and tier == "ultrafast" and base in {"gpt-6.2-astra", "gpt-6.2-sol"}:
        return False
    return models is None or base in models
