"""Per-provider model name normalization."""

from __future__ import annotations

import logging
import re
from contextlib import suppress
from typing import Any, Optional

from providers.base import is_ollama_endpoint

# First hyphen-delimited token of a bare model name → vendor slug used by aggregator APIs
# ("claude-sonnet-4.6" → "anthropic/claude-sonnet-4.6").
_VENDOR_PREFIXES: dict[str, str] = {
    "claude": "anthropic",
    "gpt": "openai",
    "o1": "openai",
    "o3": "openai",
    "o4": "openai",
    "gemini": "google",
    "gemma": "google",
    "deepseek": "deepseek",
    "glm": "z-ai",
    "kimi": "moonshotai",
    "minimax": "minimax",
    "grok": "x-ai",
    "qwen": "qwen",
    "mimo": "xiaomi",
    "trinity": "arcee-ai",
    "nemotron": "nvidia",
    "llama": "meta-llama",
    "step": "stepfun"}

# Providers whose APIs consume vendor/model slugs.
_AGGREGATOR_PROVIDERS: frozenset[str] = frozenset({
    "openrouter", "nous", "ai-gateway", "kilocode"})

# Providers that want bare names with dots replaced by hyphens.
_DOT_TO_HYPHEN_PROVIDERS: frozenset[str] = frozenset({
    "anthropic"})

# Providers that want bare names with dots preserved.
_STRIP_VENDOR_ONLY_PROVIDERS: frozenset[str] = frozenset({
    "openai-codex"})

# Providers whose native naming is authoritative -- pass through unchanged.
_AUTHORITATIVE_NATIVE_PROVIDERS: frozenset[str] = frozenset({
    "huggingface"})

# Direct providers that accept bare native names but should repair a matching
# provider/ prefix when users copy the aggregator form into config.yaml.
_MATCHING_PREFIX_STRIP_PROVIDERS: frozenset[str] = frozenset({
    "zai",
    "kimi-coding",
    "kimi-coding-cn",
    "minimax",
    "minimax-oauth",
    "minimax-cn",
    "alibaba",
    "qwen-oauth",
    "xiaomi",
    "arcee",
    "ollama-cloud",
    "nebius-token-factory",
    "custom",
    "gemini",
    "xai"})

# Providers whose API serves ``vendor/model`` ids but whose endpoint can also
# front arbitrary self-hosted models, so a bare name cannot be prefixed
# blindly. A bare id is repaired only when the curated catalogue for that
# provider holds exactly one entry ending in ``/<name>`` — a lookup, not a
# guess. NVIDIA NIM is the case in hand: build.nvidia.com serves
# ``nvidia/nemotron-…`` (and third-party ``z-ai/glm-…``), while the same
# provider id also points at local NIM containers with their own naming.
# Without this repair a bare ``nemotron-3-ultra-550b-a55b`` reaches the API
# and returns a bare ``404 page not found`` that never names the model (#78796).
_CATALOGUE_PREFIX_REPAIR_PROVIDERS: frozenset[str] = frozenset({
    "nvidia"})

# Providers whose APIs require lowercase model IDs (Xiaomi rejects ``MiMo-V2.5-Pro`` copied from
# marketing docs; only ``mimo-v2.5-pro`` works). Applied after matching-prefix stripping.
_LOWERCASE_MODEL_PROVIDERS: frozenset[str] = frozenset({
    "xiaomi"})

# DeepSeek retired ``deepseek-chat`` / ``deepseek-reasoner`` on 2026-07-24 (HTTP 400 since); saved
# configs still carry them, so they fold onto the current Flash id (thinking mode is controlled by
# extra_body.thinking on the profile). Every other id is the user's call and goes to the wire as typed:
# a shape-based allow-list swallowed the vendor's own ``deepseek-flash`` the day it shipped (#107206),
# and any new id without a ``v<N>`` marker would have met the same fate.
_DEEPSEEK_RETIRED_ALIASES: dict[str, str] = {
    "deepseek-chat": "deepseek-flash", "deepseek-reasoner": "deepseek-flash"}


def _normalize_for_deepseek(model_name: str) -> str:
    """Fold retired DeepSeek aliases onto their replacement; pass everything else through."""
    bare = _strip_vendor_prefix(model_name).lower()
    return _DEEPSEEK_RETIRED_ALIASES.get(bare, bare)


def _strip_vendor_prefix(model_name: str) -> str:
    """Remove a ``vendor/`` prefix if present."""
    return model_name.split("/", 1)[1] if "/" in model_name else model_name


def _dots_to_hyphens(model_name: str) -> str:
    return model_name.replace(".", "-")


def _normalize_provider_alias(provider_name: str) -> str:
    """Resolve provider aliases to Hermes' canonical ids."""
    raw = (provider_name or "").strip().lower()
    if not raw:
        return raw
    try:
        from hermes_cli.models import normalize_provider

        return normalize_provider(raw)
    except Exception:
        return raw


def strip_ollama_prefix(model_name: str, base_url: Optional[str]) -> str:
    """``ollama/<model>`` -> ``<model>`` when *base_url* is an Ollama endpoint, which 404s on the prefix
    (#175788). Every other endpoint keeps it: a LiteLLM-style proxy serves real ``ollama/<id>`` ids.
    Only that literal prefix goes, so ``hf.co/user/model`` and ``user/model`` stay whole."""
    prefix, _, rest = (model_name or "").strip().partition("/")
    return rest.strip() if rest.strip() and prefix.lower() == "ollama" and is_ollama_endpoint(base_url) else model_name


def same_served_model(left: Any, right: Any, base_url: Optional[str]) -> bool:
    """Whether two model names are one model at *base_url*: ``ollama/x`` and ``x`` are on an Ollama endpoint
    (:func:`strip_ollama_prefix`), and stay two models on a proxy, which can serve both."""
    left, right = (strip_ollama_prefix(str(name or "").strip(), base_url) for name in (left, right))
    return left == right


def _strip_matching_provider_prefix(model_name: str, target_provider: str) -> str:
    """Strip ``provider/`` or ``provider:`` only when the prefix matches the target provider, so
    arbitrary slash-bearing ids aren't mangled while ``zai/glm-5.1`` is repaired for ``zai``. The colon
    form is Hermes's own ``provider:model`` switch syntax (``-m openai-codex:gpt-5.6-sol``); left intact
    it reaches the wire and the Codex backend rejects it with HTTP 400 (#64787). Only the FIRST separator
    counts, so an Ollama-style ``qwen3:8b`` tag is never split on a later colon. ``custom`` is a bucket,
    not a vendor: an alias resolving to it (``ollama``) may be a real LiteLLM-style routing prefix, so
    only a literal ``custom/`` / ``custom:`` prefix is redundant there (callers that know the endpoint
    apply ``strip_ollama_prefix`` first)."""
    cut = min((i for i in (model_name.find("/"), model_name.find(":")) if i >= 0), default=-1)
    if cut < 0:
        return model_name
    prefix, remainder = model_name[:cut], model_name[cut + 1:]
    if not prefix.strip() or not remainder.strip():
        return model_name
    normalized_target = _normalize_provider_alias(target_provider)
    if normalized_target == "custom":
        return remainder.strip() if prefix.strip().lower() == "custom" else model_name
    normalized_prefix = _normalize_provider_alias(prefix)
    return remainder.strip() if normalized_prefix and normalized_prefix == normalized_target else model_name


def detect_vendor(model_name: str) -> Optional[str]:
    """Vendor slug from a bare model name: an existing ``vendor/`` prefix, the first hyphen token,
    or a ``_VENDOR_PREFIXES`` key the name starts with (``qwen3.5-plus`` → ``qwen``)."""
    name = model_name.strip()
    if not name:
        return None
    if "/" in name:
        return name.split("/", 1)[0].lower() or None
    name_lower = name.lower()
    first_token = name_lower.split("-")[0]
    if first_token in _VENDOR_PREFIXES:
        return _VENDOR_PREFIXES[first_token]
    return next((vendor for prefix, vendor in _VENDOR_PREFIXES.items() if name_lower.startswith(prefix)), None)


def _prepend_vendor(model_name: str) -> str:
    """Prepend the detected ``vendor/`` for aggregators; names with ``/`` or no detectable vendor
    pass through (the aggregator may still accept them)."""
    if "/" in model_name:
        return model_name
    vendor = detect_vendor(model_name)
    return f"{vendor}/{model_name}" if vendor else model_name


def _repair_prefix_from_catalogue(model_name: str, provider: str) -> str:
    """Restore a dropped ``vendor/`` prefix only when the bare id matches **exactly one** curated
    entry for this provider modulo the prefix — a lookup, never a guess from name shape."""
    if "/" in model_name:
        return model_name
    try:
        from hermes_cli.models import static_catalog
    except Exception:
        return model_name
    # Compare against the catalogue's own suffix, tag included: a bare ``…:free`` id must resolve to
    # the ``:free`` entry, not its paid sibling.
    needle = model_name.strip().lower()
    catalogue = static_catalog(provider) or []
    matches = {e for e in catalogue if "/" in e and e.split("/", 1)[1].strip().lower() == needle}
    return matches.pop() if len(matches) == 1 else model_name


def suggest_prefixed_model_id(provider: str, model_name: str) -> Optional[str]:
    """Prefixed catalogue id for a bare *model_name* if unambiguous, else ``None`` — the diagnostic
    counterpart to :func:`_repair_prefix_from_catalogue` for explaining a content-free 404."""
    name = (model_name or "").strip()
    if not name or "/" in name:
        return None
    try:
        canonical = _normalize_provider_alias(provider)
    except Exception:
        return None
    repaired = _repair_prefix_from_catalogue(name, canonical)
    return repaired if repaired != name else None


def _named_custom_provider_model_ids(provider: str) -> Optional[frozenset[str]]:
    """Lower-cased model ids declared by a *named* custom provider (``custom:<name>``), else ``None``.

    Bare ``custom`` is a catch-all bucket rather than a provider entry and declares no catalogue, so
    it keeps the pass-through behaviour ``_strip_matching_provider_prefix`` documents.
    """
    target = _normalize_provider_alias(provider)
    if not target.startswith("custom:") or not target[len("custom:"):].strip():
        return None
    try:
        from hermes_cli.config_providers import get_compatible_custom_providers
        from hermes_cli.runtime_provider_custom import custom_provider_aliases

        entries = get_compatible_custom_providers()
    except Exception:
        return None
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        display_name = entry.get("name")
        if not isinstance(display_name, str) or not display_name.strip():
            continue
        if target not in custom_provider_aliases(display_name, str(entry.get("provider_key") or "")):
            continue
        models = entry.get("models")
        if not isinstance(models, dict) or not models:
            return None
        ids = frozenset(k.strip().lower() for k in models if isinstance(k, str) and k.strip())
        return ids or None
    return None


def _strip_foreign_vendor_prefix_for_named_custom_provider(model_name: str, provider: str) -> str:
    """Drop a foreign ``vendor/`` prefix for a named custom provider — by lookup, never by shape.

    A ``custom:<name>`` endpoint declares its own catalogue (``models:`` in config.yaml). When that
    catalogue holds the bare id and not the prefixed one, the prefix is an aggregator spelling the
    endpoint will 404 on — the mirror of :func:`_repair_prefix_from_catalogue`, which restores a
    *dropped* prefix for the providers that need one. Both are lookups against the provider's own
    declared ids: an id the provider does not declare is returned untouched, so a genuine endpoint
    problem keeps its own classification instead of being silently rewritten.
    """
    if "/" not in model_name:
        return model_name
    ids = _named_custom_provider_model_ids(provider)
    if not ids:
        return model_name
    prefix, remainder = model_name.split("/", 1)
    # An empty side is not a vendor prefix — the same guard ``_strip_matching_provider_prefix`` applies.
    if not prefix.strip() or not remainder.strip():
        return model_name
    bare = remainder.strip()
    if bare.lower() in ids and model_name.strip().lower() not in ids:
        return bare
    return model_name


def normalize_model_for_provider(model_input: str, target_provider: str) -> str:
    """Translate a model name (bare, vendor-prefixed or native) into what the target provider's API
    expects. ``target_provider`` should already be canonical. Never raises."""
    name = (model_input or "").strip()
    if not name:
        return name
    provider = _normalize_provider_alias(target_provider)

    if provider in _AGGREGATOR_PROVIDERS:
        return _prepend_vendor(name)

    # OpenCode Zen / Go are flat-namespace resellers: /v1/models returns bare IDs and inference 401s
    # vendor-prefixed names, so strip ANY leading ``vendor/`` (commonly copied from aggregator slugs).
    from hermes_cli.models import opencode_provider_family

    _oc_family = opencode_provider_family(provider)
    if _oc_family is not None:
        if "/" in name:
            name = name.split("/", 1)[1].strip() or name
        if _oc_family == "opencode-zen" and name.lower().startswith("claude-"):
            return _dots_to_hyphens(name)
        return name

    if provider in _DOT_TO_HYPHEN_PROVIDERS:
        bare = _strip_matching_provider_prefix(name, provider)
        return bare if "/" in bare else _dots_to_hyphens(bare)

    # A profile that owns its id space (alias table, dash-to-dot repair) answers first; a wrong
    # notation otherwise hits HTTP 400 model_not_supported. See issue #6879.
    from providers import get_provider_profile

    profile = get_provider_profile(provider)
    try:
        normalized = profile.normalize_model_id(name) if profile is not None else None
    except Exception:  # a plugin hook failing must not break normalization: generic rules take over
        logging.getLogger(__name__).debug("normalize_model_id(%s) failed", provider, exc_info=True)
        normalized = None
    if normalized:
        return normalized

    if provider in _STRIP_VENDOR_ONLY_PROVIDERS:
        stripped = _strip_matching_provider_prefix(name, provider)
        if stripped == name and name.startswith(("openai/", "openai:")):
            return name[len("openai/"):]  # openai-codex maps openai/gpt-5.4 and openai:gpt-5.4 -> gpt-5.4
        return stripped

    if provider == "deepseek":
        bare = _strip_matching_provider_prefix(name, provider)
        return bare if "/" in bare else _normalize_for_deepseek(bare)

    if provider in _MATCHING_PREFIX_STRIP_PROVIDERS:
        result = _strip_matching_provider_prefix(name, provider)
        return result.lower() if provider in _LOWERCASE_MODEL_PROVIDERS else result

    # Unknown names (a local NIM container, a proxied model) pass through untouched.
    if provider in _CATALOGUE_PREFIX_REPAIR_PROVIDERS:
        return _repair_prefix_from_catalogue(name, provider)

    # A *named* custom provider declares its own catalogue, so a foreign ``vendor/`` prefix is
    # provably an aggregator spelling when that catalogue holds the bare id and not the prefixed one
    # — a lookup, never a guess. Bare ``custom`` is excluded on purpose: there a ``vendor/`` prefix
    # may be the routing prefix a LiteLLM-style proxy requires (#93980, #93983).
    if provider.startswith("custom:"):
        return _strip_foreign_vendor_prefix_for_named_custom_provider(name, provider)

    # Authoritative native providers, custom and all others: pass through as-is.
    return name


def startup_spelling(model: Any, provider: str, base_url: Any) -> Any:
    """The id an agent on this route starts *model* under: the same model, respelled for a provider with its own
    ids. An aggregator keeps the id as typed."""
    with suppress(Exception):  # a failed respelling keeps the configured id
        if provider not in _AGGREGATOR_PROVIDERS:
            return normalize_model_for_provider(strip_ollama_prefix(model, base_url), provider)
    return model


def startup_model(provider: str, base_url: Any, model: Any) -> Any:
    """The model an agent built for this route starts on: *model* respelled for the provider, then replaced where
    the endpoint serves only its own (the Nous welcome host). Shared by agent start and the delegation preflight."""
    from hermes_cli.anon_auth import pin_model_for_route  # health: allow PLC0415 -- pulls the sign-in stack
    return pin_model_for_route(provider, base_url, startup_spelling(model, provider, base_url))
