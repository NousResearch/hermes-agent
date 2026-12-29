"""OpenAI data-residency hosts that may receive a fast ``service_tier``.

Regional support is published per region and per model, so ``*.api.openai.com`` is not a license:
au/jp/in serve "Standard pay-as-you-go only", ca/sg/kr/gb have no regional processing, and EU Fast
excludes GPT-6 Astra and GPT-6 Sol. Ultrafast needs no second table: only Ultrafast models get that
tier. GPT-6.2 adds EU Fast, but its Ultrafast tier remains US-only. No regional host documents Flex,
so Flex goes to the global endpoint only.
https://developers.openai.com/api/docs/guides/data-residency
https://developers.openai.com/api/docs/guides/fast-mode#is-fast-mode-compatible-with-data-residency-zero-data-retention-and-a-baa
"""

from typing import Optional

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
    if host not in _FAST_REGION_MODELS or tier == "flex":
        return False
    models = _FAST_REGION_MODELS[host]
    base = _strip_vendor_prefix(strip_codex_context_variant_suffix(str(model_id or ""))).split(":")[0]
    # GPT-6.2 Fast supports EU residency, but Ultrafast supports US residency only.
    if host == "eu.api.openai.com" and tier == "ultrafast" and base in {"gpt-6.2-astra", "gpt-6.2-sol"}:
        return False
    return models is None or base in models


def openai_model_slug(model_id: Optional[str]) -> str:
    """The wire slug OpenAI's per-model tier tables name: no vendor prefix, ``:variant`` or Hermes ``-900k`` alias."""
    from agent.model_metadata import strip_codex_context_variant_suffix
    from hermes_cli.models import _strip_vendor_prefix

    return _strip_vendor_prefix(strip_codex_context_variant_suffix(str(model_id or ""))).split(":")[0]


def model_supports_flex(model_id: Optional[str]) -> bool:
    """OpenAI Flex (``service_tier: "flex"``) is published per model, like Ultrafast."""
    from hermes_cli.models_catalog_static import _OPENAI_FLEX_MODELS

    return openai_model_slug(model_id) in _OPENAI_FLEX_MODELS


def openai_per_model_tier(model_id: Optional[str], tier: str, provider: Optional[str],
                          base_url: Optional[str]) -> Optional[dict]:
    """Ultrafast or Flex for a route the fast gate already accepted; None when the model lacks it.

    Neither falls back to another tier: Ultrafast never becomes Priority, and Flex (cheaper, slower) is
    never mapped onto Anthropic or xAI speed params, which bill more. Flex is the direct API's only:
    the Codex route (ChatGPT sign-in) has no Flex tier."""
    from agent.codex_headers import is_official_codex_base_url
    from hermes_cli.models import model_supports_ultrafast, normalize_provider

    if tier == "ultrafast":
        return {"service_tier": "ultrafast"} if model_supports_ultrafast(model_id) else None
    if normalize_provider(provider) == "openai-codex" or is_official_codex_base_url(str(base_url or "")):
        return None
    return {"service_tier": "flex"} if model_supports_flex(model_id) else None
