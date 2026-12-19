"""Live-catalog and credential guards for ``detect_provider_for_model``.

Split out of ``hermes_cli.models``. The detection ladder there consults static catalogs, then the
OpenRouter catalog, and its answer used to be applied blindly. Two guards close the class of
"put the user on a provider they never selected":

* the CURRENT provider's live catalog outranks every static guess (Codex early-access ids, Nous
  Portal slugs, Ollama Cloud models absent from ``_PROVIDER_MODELS`` — #97487, the $100 Astra
  incident);
* an auto-detected TARGET must be a provider the user has credentials for. Guessing a vendor the
  user never signed into either 401s or, for OpenRouter (whose runtime resolves with an empty key
  instead of raising), silently bills a metered aggregator.
"""

from __future__ import annotations

from typing import Optional

# Providers where the ladder's own OpenRouter step is the answer, or where there is no catalog to
# consult; ``custom`` endpoints are never auto-switched away from (handled upstream).
_SKIP = frozenset({"", "auto", "openrouter", "custom"})


def current_provider_catalog_match(model_name: str, current_provider: str) -> Optional[str]:
    """Return the current provider's own spelling of *model_name* when its live (disk-cached)
    catalog serves it — exact id, or the bare part after ``vendor/`` — else ``None``.

    Goes through :func:`hermes_cli.models.cached_provider_model_ids` (1h TTL, stale-while-
    revalidate) so a model switch does not block on a cold ``/v1/models`` round-trip in the
    common case; a fetch failure yields an empty catalog and the ladder continues unchanged."""
    from hermes_cli.models import cached_provider_model_ids, normalize_provider

    provider = (current_provider or "").strip().lower()
    if provider in _SKIP or provider.startswith("custom:") or normalize_provider(provider) in _SKIP:
        return None
    wanted = (model_name or "").strip().lower()
    if not wanted:
        return None
    try:
        catalog = cached_provider_model_ids(provider)
    except Exception:
        return None
    return next((mid for mid in catalog if mid.lower() == wanted), None) or next(
        (mid for mid in catalog if "/" in mid and mid.split("/", 1)[1].lower() == wanted), None)


def current_provider_owns_vendor(model_name: str, current_provider: str) -> bool:
    """True when *model_name* belongs to the vendor a single-vendor first-party provider natively
    serves (``gpt-6-astra`` on ``openai-codex``, ``grok-4.6`` on ``xai-oauth``).

    A first-party session plus that vendor's own id is a selection, not a guess: when the live
    catalog could not confirm the id (fetch failed, static fallback lags an early-access rollout)
    the answer is "stay and let the vendor accept or reject it", never "a reseller lists it, so
    switch there". Aggregators, custom endpoints and multi-vendor resellers (nvidia, alibaba, ...)
    have no single native vendor and are skipped."""
    from hermes_cli.model_normalize import detect_vendor

    vendor = detect_vendor(model_name or "")
    return bool(vendor) and native_vendor(current_provider) == vendor


def native_first(providers: list[str], model_name: str) -> list[str]:
    """*providers* (ladder order) with the model vendor's first-party home moved ahead of
    resellers relisting the same id: ``deepseek-flash`` → ``deepseek`` before MiniMax/DashScope."""
    from hermes_cli.model_normalize import detect_vendor

    vendor = detect_vendor(model_name or "")
    return sorted(providers, key=lambda p: not vendor or native_vendor(p) != vendor)


def _single_vendor(model_ids) -> Optional[str]:
    """The vendor every id classifies to, else ``None``. An id the classifier cannot place
    (Bedrock ``us.anthropic.claude-…``) is evidence the catalog is NOT single-vendor."""
    from hermes_cli.model_normalize import detect_vendor

    vendors = {detect_vendor(mid) for mid in model_ids}
    return next(iter(vendors)) if len(vendors) == 1 and None not in vendors else None


def owned_models(provider: str) -> list[str]:
    """The ids *provider*'s static catalog OWNS — the one seam for vendor/family inference
    (``native_vendor``, the family exemption in ``static_model_provider_conflict``, alias
    families). Listing checks (pickers, "is this id offered here") keep the full catalog.

    A relisting is a foreign id whose home is another provider's raw single-vendor catalog
    (MiniMax relisting ``DeepSeek-Flash``): when dropping relistings leaves one vendor, the
    catalog owns only that vendor's ids. Homes come from one pass over the raw catalogs, so
    there is no recursion. Multi-vendor resellers (DashScope, OpenCode, ...) own their whole
    catalog, exactly as before relistings existed."""
    from hermes_cli.model_normalize import detect_vendor
    from hermes_cli.models import _AGGREGATOR_PROVIDERS, normalize_provider, static_catalog, static_catalog_providers

    normalized = normalize_provider(provider)
    own = list(static_catalog(normalized))
    if not own or _single_vendor(own) or normalized in _AGGREGATOR_PROVIDERS:
        return own
    homed = {mid.lower() for p in static_catalog_providers()
             if p != normalized and p not in _AGGREGATOR_PROVIDERS and _single_vendor(cat := static_catalog(p))
             for mid in cat}
    rest = [mid for mid in own if mid.lower() not in homed]
    vendor = _single_vendor(rest) if rest else None
    return [mid for mid in own if detect_vendor(mid) == vendor] if vendor else own


def native_vendor(provider: str) -> Optional[str]:
    """The one vendor whose first-party home *provider* is: every id it OWNS
    (``owned_models``) classifies to that vendor. ``None`` for aggregators, custom endpoints
    and multi-vendor resellers."""
    from hermes_cli.models import _AGGREGATOR_PROVIDERS, normalize_provider

    provider = (provider or "").strip().lower()
    if provider in _SKIP or provider.startswith("custom:"):
        return None
    normalized = normalize_provider(provider)
    if normalized in _SKIP or normalized in _AGGREGATOR_PROVIDERS:
        return None
    return _single_vendor(owned_models(normalized))


def provider_has_credentials(provider: str) -> bool:
    """Whether *provider* can be switched to without the user typing a key: env/.env key, auth
    store login, or a usable credential-pool entry. ``custom``/``custom:*`` targets only come out
    of the ladder when the user declared them in config, so they count as authenticated."""
    from hermes_cli.auth import get_auth_status, has_usable_secret
    from hermes_cli.config import get_env_value_prefer_dotenv

    pid = (provider or "").strip().lower()
    if not pid:
        return False
    if pid == "custom" or pid.startswith("custom:"):
        return True
    try:
        if pid == "openrouter" and has_usable_secret(get_env_value_prefer_dotenv("OPENROUTER_API_KEY")):
            return True
        status = get_auth_status(pid) or {}
        if status.get("logged_in") or status.get("configured"):
            return True
        from agent.credential_pool import load_pool

        pool = load_pool(pid)
        return bool(pool.has_credentials() and pool.has_available())
    except Exception:
        return False
