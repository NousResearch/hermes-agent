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

import re
from typing import Optional

# Providers where the ladder's own OpenRouter step is the answer, or where there is no catalog to
# consult; ``custom`` endpoints are never auto-switched away from (handled upstream).
_SKIP = frozenset({"", "auto", "openrouter", "custom"})


def current_provider_catalog_match(model_name: str, current_provider: str) -> Optional[str]:
    """Return the current provider's own spelling of *model_name* when its live (disk-cached)
    catalog serves it — exact id, bare part after ``vendor/``, or a context-window variant —
    else ``None``.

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
    exact = next((mid for mid in catalog if mid.lower() == wanted), None) or next(
        (mid for mid in catalog if "/" in mid and mid.split("/", 1)[1].lower() == wanted), None)
    if exact is not None:
        return exact

    context_suffix = re.compile(r"\[[0-9]+[km]\]\Z")
    if context_suffix.search(wanted):
        return None  # An explicit context variant must still match as written.

    first_variant = None
    for mid in catalog:
        normalized = mid.lower()
        suffix = context_suffix.search(normalized)
        if suffix is None:
            continue
        base = normalized[:suffix.start()]
        if base != wanted and base.partition("/")[2] != wanted:
            continue
        if suffix.group() == "[1m]":
            return mid
        if first_variant is None:
            first_variant = mid
    return first_variant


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


def owned_models(provider: str) -> list[str]:
    """The ids *provider*'s static catalog OWNS — the one seam for vendor/family inference
    (``native_vendor``, the family exemption in ``static_model_provider_conflict``, alias
    families). Listing checks (pickers, "is this id offered here") keep the full catalog.
    Owned = the catalog minus the provider's declared relistings (``_RELISTED_MODELS``); the key
    is used as given, exactly like ``static_catalog``."""
    from hermes_cli.models import static_catalog
    from hermes_cli.models_catalog_static import _RELISTED_MODELS

    relisted = _RELISTED_MODELS.get(provider, frozenset())
    return [mid for mid in static_catalog(provider) if mid.lower() not in relisted]


def native_vendor(provider: str) -> Optional[str]:
    """The one vendor whose first-party home *provider* is: every id it OWNS
    (``owned_models``) classifies to that vendor. ``None`` for aggregators, custom endpoints
    and multi-vendor resellers. An id the classifier cannot place (Bedrock
    ``us.anthropic.claude-…``) is evidence the provider is NOT single-vendor."""
    from hermes_cli.model_normalize import detect_vendor
    from hermes_cli.models import _AGGREGATOR_PROVIDERS, normalize_provider

    provider = (provider or "").strip().lower()
    if provider in _SKIP or provider.startswith("custom:"):
        return None
    normalized = normalize_provider(provider)
    if normalized in _SKIP or normalized in _AGGREGATOR_PROVIDERS:
        return None
    vendors = {detect_vendor(mid) for mid in owned_models(normalized)}
    return next(iter(vendors)) if len(vendors) == 1 and None not in vendors else None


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


def _live_pool_rows(provider: str) -> list[dict]:
    """*provider*'s stored credential rows, without those its service refused for good (``STATUS_DEAD``)."""
    from agent.credential_pool import STATUS_DEAD
    from hermes_cli.auth import read_credential_pool

    return [row for row in read_credential_pool(provider) if isinstance(row, dict) and row.get("last_status") != STATUS_DEAD]


def has_stored_login(provider: str) -> bool:
    """Whether *provider* has a renewable login on disk, expired or not. Nothing is renewed or written."""
    from hermes_cli.auth import get_provider_auth_state

    state = get_provider_auth_state(provider) or {}
    logins = [state, state.get("tokens"), *_live_pool_rows(provider)]
    return any(isinstance(login, dict) and login.get("refresh_token") for login in logins)


def stored_login_status(provider: str) -> dict:
    """``get_auth_status`` for a display: a stored login counts as it is, where some status readers renew it."""
    from hermes_cli.auth import get_auth_status

    return {"logged_in": True} if has_stored_login(provider) else get_auth_status(provider)


def _is_custom_alias(pid: str) -> bool:
    """Bare ``custom`` or a local-server name for it (``ollama``, ``vllm``); llama.cpp has its own managed server."""
    from hermes_cli.providers import LLAMACPP_ALIASES
    from hermes_cli.runtime_provider import _resolves_to_custom

    return pid == "custom" or (pid not in LLAMACPP_ALIASES and _resolves_to_custom(pid))


def is_custom_endpoint(provider: str) -> bool:
    """A server the user configured (bare ``custom``, a local server's name or a named entry), not a built-in."""
    from hermes_cli.runtime_provider_custom import has_named_custom_provider

    return _is_custom_alias((provider or "").strip().lower()) or has_named_custom_provider(provider)


def configured_route(provider: str, target_model: Optional[str] = None) -> dict:
    """``{provider, base_url}`` of *provider* from config alone: no credential is resolved, so no login is
    renewed. ``base_url`` is "" for a built-in's own endpoint and when nothing configures one."""
    from hermes_cli.runtime_provider import _config_base_url_for_provider, _get_model_config
    from hermes_cli.runtime_provider_backends import _openrouter_endpoint
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider, session_provider_identity

    if entry := _get_named_custom_provider(provider, resolve_credentials=False):
        return {"provider": provider, "base_url": entry["base_url"]}
    model_cfg = _get_model_config()
    if not _is_custom_alias(provider.strip().lower()):
        return {"provider": provider, "base_url": _config_base_url_for_provider(model_cfg, provider)}
    base_url, from_config, is_openrouter, _ = _openrouter_endpoint("custom", model_cfg, None)
    if is_openrouter and not from_config:
        return {"provider": provider, "base_url": ""}  # the resolver's last resort, not a custom endpoint
    return {"provider": session_provider_identity("custom", provider, base_url, target_model), "base_url": base_url}


def saved_provider_is_gone(provider: str, base_url: Optional[str] = None) -> bool:
    """Whether a saved route's *provider* can no longer run: removed from the config, or without the stored
    login or key it needs. Read-only: a stored login that expired counts as present, since only its next
    use renews it."""
    from hermes_cli.auth import PROVIDER_REGISTRY, resolve_api_key_provider_credentials
    from hermes_cli.providers import LLAMACPP_ALIASES
    from hermes_cli.runtime_provider_custom import has_named_custom_provider, is_routable_provider

    pid = (provider or "").strip().lower()
    if pid in LLAMACPP_ALIASES and not has_named_custom_provider(provider):
        return False  # with the local server off the chat's messages wait for it, never on the default route
    if pid == "custom" and base_url:
        return False  # an address of its own, whatever ``providers.custom`` is
    if _is_custom_alias(pid) and not has_named_custom_provider(provider):
        return not configured_route(pid)["base_url"]
    if not is_routable_provider(provider):
        return True
    row = PROVIDER_REGISTRY.get(pid)
    if has_named_custom_provider(provider) or (pid != "openrouter" and (
            row is None or not row.auth_type.startswith(("api_key", "oauth")))):
        return False  # a configured endpoint, or a login only its own tool can judge
    if has_stored_login(pid):
        return False
    if pid in ("anthropic", "minimax-oauth", "qwen-oauth") and any(row.get("access_token") for row in _live_pool_rows(pid)):
        return False  # a long-lived token or a pasted key
    if pid == "anthropic":
        from agent.anthropic_credentials import read_claude_code_credentials, read_hermes_oauth_credentials
        if any((read() or {}).get("accessToken") for read in (read_hermes_oauth_credentials, read_claude_code_credentials)):
            return False
    from hermes_cli.doctor_config import _provider_credential_present
    if _provider_credential_present(pid):
        return False
    # The runtime's own lookup: a server that takes requests without a key (LM Studio) gets a placeholder.
    return row is None or row.auth_type != "api_key" or not resolve_api_key_provider_credentials(pid)["api_key"]
