"""Custom endpoint keys, provider matching and pool strategy."""

from __future__ import annotations

from typing import Any, Optional

from agent.credential_pool.entries import (
    CUSTOM_POOL_PREFIX,
    STRATEGY_FILL_FIRST,
    SUPPORTED_POOL_STRATEGIES,
)
from agent.custom_entry_pool import bare_custom_owns_keyed_pool
from hermes_cli.auth import read_credential_pool


def _load_config_safe() -> Optional[dict]:
    """Read-only config (``load_config_readonly`` skips the per-row deepcopy), None on any error.
    Inside ``frozen_runtime_config`` it is the session's frozen config: a key rotated in config.yaml
    must never seed a frozen session's pool."""
    try:
        from hermes_cli.config import load_config_readonly
        from hermes_cli.runtime_provider import _FROZEN_RUNTIME_CONFIG
        return _FROZEN_RUNTIME_CONFIG.get() or load_config_readonly()
    except Exception:
        return None


# --- Custom (OpenAI-compatible) endpoint pool keys ---


def _normalize_custom_pool_name(name: str) -> str:
    """Normalize a custom provider name for use as a pool key suffix."""
    return name.strip().lower().replace(" ", "-")


def _norm_url(url: Any) -> str:
    return str(url or "").strip().rstrip("/")


def _iter_custom_providers(config: Optional[dict] = None):
    """Yield ``(normalized_name, entry)`` from the merged custom-provider config view."""
    if config is None:
        config = _load_config_safe()
    if config is None:
        return
    try:
        from hermes_cli.config import get_compatible_custom_providers

        custom_providers = get_compatible_custom_providers(config)
    except Exception:
        return
    for entry in custom_providers or ():
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            yield _normalize_custom_pool_name(entry["name"]), entry


def _custom_entry_name_aliases(norm_name: str, entry: dict[str, Any]) -> set:
    aliases = {norm_name}
    provider_key = _normalize_custom_pool_name(str(entry.get("provider_key") or ""))
    if provider_key:
        aliases.add(provider_key)
    return aliases


def _requested_custom_name_aliases(provider_name: str) -> set:
    normalized = _normalize_custom_pool_name(provider_name)
    aliases = {normalized} if normalized else set()
    if normalized.startswith(CUSTOM_POOL_PREFIX):
        suffix = _normalize_custom_pool_name(normalized[len(CUSTOM_POOL_PREFIX):])
        if suffix:
            aliases.add(suffix)
    return aliases


def _pool_keys_for_custom_entry(
    norm_name: str, entry: dict[str, Any], config: Optional[dict] = None,
) -> list[str]:
    """Durable ``providers.<key>`` slug first, then legacy ``custom:<name>``, unless another entry's
    config key names that pool more closely (:func:`_custom_pool_owner`): it holds that entry's keys."""
    from agent.custom_entry_pool import declared_credential, entry_declares_credential
    from hermes_cli.providers import custom_provider_match_rank

    def held(key: str) -> bool:
        owner = _custom_pool_owner(key, config)
        if owner is None or owner.get("provider_key") == entry.get("provider_key"):
            return True
        ranks = [custom_provider_match_rank(key, e.get("provider_key"), name)
                 for e, name in ((owner, owner["name"]), (entry, norm_name))]  # a caller's entry may hold only its key
        # Entries with one display name and address (the v12 migration writes one per model: ``x``, ``x-1``) share
        # that name's pool, unless this one declares another credential: the pool is seeded with the owner's.
        if ranks[0] and norm_name == _normalize_custom_pool_name(owner["name"]) and (
                _norm_url(owner.get("base_url")) == _norm_url(entry.get("base_url"))):
            # A session snapshot's owner carries no secret to compare, only that it declares one.
            return "declares_credential" in entry or not entry_declares_credential(entry) or (
                declared_credential(entry) == declared_credential(owner))
        return ranks[0] >= ranks[1]
    keys = _claimed_pool_keys(norm_name, entry)
    # ``custom:<key>`` runs on a keyed entry whatever its display name; contested by another entry's name, that
    # pool is its own too. Uncontested it stays unclaimed: a tool may read ``custom:<x>`` as vendor x's own key.
    own = f"{CUSTOM_POOL_PREFIX}{_normalize_custom_pool_name(str(entry.get('provider_key') or ''))}"
    if own not in keys and _custom_pool_owner(own, config) is not None:
        keys.append(own)
    return [key for key in keys if held(key)]


def _claimed_pool_keys(norm_name: str, entry: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    provider_key = _normalize_custom_pool_name(str(entry.get("provider_key") or ""))
    for key in (provider_key, f"{CUSTOM_POOL_PREFIX}{norm_name}" if norm_name else ""):
        normalized = key.strip().lower()
        if normalized and normalized not in keys:
            keys.append(normalized)
    return keys


def _names_pool(pool_key: str, norm_name: str, entry: dict[str, Any]) -> bool:
    """Whether the entry's display name or config key spells *pool_key*, with or without ``custom:``."""
    provider_key = _normalize_custom_pool_name(str(entry.get("provider_key") or ""))
    return pool_key in (*_claimed_pool_keys(norm_name, entry), f"{CUSTOM_POOL_PREFIX}{provider_key}")


def custom_provider_pool_key_candidates(
    base_url: Optional[str], provider_name: Optional[str] = None, config: Optional[dict] = None,
) -> list[str]:
    """Return pool keys to try for a custom endpoint: the durable ``providers.<key>`` slug
    (``hermes auth add <key>``), then legacy ``custom:<display-name>``, so a populated pool is not
    skipped for the ``no-key-required`` placeholder. ``config`` is a frozen route's config: ITS
    entry owns the endpoint, so a live edit of that entry's URL neither drops nor redirects the pool.
    """
    # A named pool holds credentials for its configured endpoint only: a launch-overridden base_url
    # must not inherit them (R2-M1), nor borrow a sibling's by URL.
    from agent.custom_entry_pool import custom_entry_for_endpoint
    match = custom_entry_for_endpoint(base_url, provider_name, config)
    return _pool_keys_for_custom_entry(*match, config) if match else []


def get_custom_provider_pool_key(base_url: Optional[str], provider_name: Optional[str] = None) -> Optional[str]:
    """Preferred pool key for a custom provider: durable slug, else ``custom:<name>``.

    When provider_name is given, match by name first so two custom providers
    sharing a base_url keep separate keys.
    """
    candidates = custom_provider_pool_key_candidates(base_url, provider_name)
    return candidates[0] if candidates else None


def list_custom_pool_providers() -> list[str]:
    """Return all 'custom:*' pool keys that have entries in auth.json."""
    pool_data = read_credential_pool(None)
    return sorted(
        key for key in pool_data
        if key.startswith(CUSTOM_POOL_PREFIX)
        and isinstance(pool_data.get(key), list)
        and pool_data[key]
    )


def _get_custom_provider_config(pool_key: str) -> Optional[dict[str, Any]]:
    """Return the custom_providers config entry matching a pool key like 'custom:together.ai'."""
    return _custom_pool_owner(pool_key)


def _custom_pool_owner(pool_key: str, config: Optional[dict] = None) -> Optional[dict[str, Any]]:
    """The entry a ``custom:<x>`` pool belongs to, among those named or keyed ``<x>`` and one keyed exactly
    ``custom:<x>``: the closest by config key. None when no entry is named ``<x>``."""
    from hermes_cli.providers import custom_provider_match_rank
    if not pool_key.startswith(CUSTOM_POOL_PREFIX):
        return None
    suffix = pool_key[len(CUSTOM_POOL_PREFIX):]
    claims = [(norm_name == suffix, entry) for norm_name, entry in _iter_custom_providers(config)
              if _names_pool(pool_key, norm_name, entry)]
    if not any(named for named, _ in claims):
        return None
    return min((entry for _, entry in claims),
               key=lambda e: custom_provider_match_rank(pool_key, e.get("provider_key"), e["name"]))


def get_pool_strategy(provider: str) -> str:
    """Return the configured selection strategy for a provider."""
    config = _load_config_safe()
    strategies = config.get("credential_pool_strategies") if config else None
    if not isinstance(strategies, dict):
        return STRATEGY_FILL_FIRST
    strategy = str(strategies.get(provider, "") or "").strip().lower()
    return strategy if strategy in SUPPORTED_POOL_STRATEGIES else STRATEGY_FILL_FIRST


def _keyed_custom_pool_matches(
    pool_provider: str,
    provider_norm: str,
    base_url: Optional[str],
) -> bool:
    """Match a durable ``providers.<key>`` pool against runtime identities."""
    runtime_url = _norm_url(base_url)
    if not runtime_url:
        return False
    try:
        for normalized_name, entry in _iter_custom_providers():
            provider_key = _normalize_custom_pool_name(str(entry.get("provider_key") or ""))
            if provider_key != pool_provider:
                continue
            aliases = _custom_entry_name_aliases(normalized_name, entry) | {f"{CUSTOM_POOL_PREFIX}{normalized_name}"}
            if provider_key:
                aliases.add(f"{CUSTOM_POOL_PREFIX}{provider_key}")
            configured_url = _norm_url(entry.get("base_url"))
            if provider_norm == "custom":
                return runtime_url == configured_url and bare_custom_owns_keyed_pool(base_url, pool_provider)
            runtime_aliases = _requested_custom_name_aliases(provider_norm)
            return bool(runtime_aliases & aliases) and runtime_url == configured_url
    except Exception:
        return False
    return False


def _legacy_custom_pool_matches(
    pool_provider: str,
    provider_norm: str,
    runtime_url: str,
) -> bool:
    """Match a legacy ``custom:<name>`` pool against a named runtime identity."""
    try:
        if (entry := _custom_pool_owner(pool_provider)) is not None:
            aliases = set()
            for value in (entry.get("name"), entry.get("provider_key")):
                alias = _normalize_custom_pool_name(str(value or ""))
                if alias:
                    aliases.add(alias)
                    if alias.startswith(CUSTOM_POOL_PREFIX):
                        aliases.add(alias[len(CUSTOM_POOL_PREFIX):])
            configured_url = _norm_url(entry.get("base_url"))
            runtime_aliases = {_normalize_custom_pool_name(provider_norm)}
            if provider_norm.startswith(CUSTOM_POOL_PREFIX):
                runtime_aliases.add(_normalize_custom_pool_name(provider_norm[len(CUSTOM_POOL_PREFIX):]))
            return bool(runtime_aliases & aliases) and runtime_url == configured_url
    except Exception:
        return False
    return False


def credential_pool_entry_serves_endpoint(entry: Any, base_url: Any) -> bool:
    """Whether a pooled credential may be bound to a session running at ``base_url``. ``_swap_credential``
    adopts the entry's base_url too, so a same-provider entry for another endpoint (public OpenAI vs. an
    Azure resource) would send the session's requests — and the entry's key — to the wrong host (#68237).
    Entries or sessions without endpoint metadata (legacy adapters, test doubles) cannot rebind and are accepted."""
    if not isinstance(base_url, str) or not base_url:
        return True
    entry_url = getattr(entry, "runtime_base_url", None) or getattr(entry, "base_url", None)
    if not isinstance(entry_url, str) or not entry_url:
        return True
    from hermes_cli.route_identity import normalize_route_base_url
    return normalize_route_base_url(entry_url) == normalize_route_base_url(base_url)


def credential_pool_matches_provider(
    pool_or_provider: Any,
    provider: Optional[str],
    *,
    base_url: Optional[str] = None,
) -> bool:
    """Return whether a pool belongs to the requested runtime provider.

    Named custom endpoints may use three identities: the live agent can retain
    the configured name/provider key, newer runtime paths normalize it to
    ``custom``, and the pool may be keyed as the durable ``providers.<key>``
    slug or as legacy ``custom:<name>``. Accept those aliases only when the
    runtime endpoint belongs to the same configured custom provider. Empty
    identities fail closed. Legacy pool adapters without a ``provider``
    attribute remain compatible; production pools are scoped.
    """
    raw_pool_provider = getattr(pool_or_provider, "provider", None)
    if raw_pool_provider is None:
        if not isinstance(pool_or_provider, str):
            # Lightweight/unscoped pool adapters (old plugins, tests) may
            # expose only select()/has_credentials().
            return True
        raw_pool_provider = pool_or_provider
    pool_provider = str(raw_pool_provider or "").strip().lower()
    provider_norm = str(provider or "").strip().lower()
    if not pool_provider or not provider_norm:
        return False
    if not pool_provider.startswith(CUSTOM_POOL_PREFIX):
        if pool_provider == provider_norm:
            return True
        return _keyed_custom_pool_matches(pool_provider, provider_norm, base_url)
    if provider_norm == "custom":
        try:
            matched_pool = get_custom_provider_pool_key(base_url or "")
            if str(matched_pool or "").strip().lower() == pool_provider:
                return True
            candidates = custom_provider_pool_key_candidates(base_url or "")
        except Exception:
            return False
        return pool_provider in {str(key).strip().lower() for key in candidates}

    runtime_url = _norm_url(base_url)
    if not runtime_url:
        return False
    return _legacy_custom_pool_matches(pool_provider, provider_norm, runtime_url)


def resolve_runtime_pool_key(provider: Optional[str], base_url: Optional[str]) -> str:
    """Resolve the credential-pool key for a runtime provider identity.

    Named custom runtimes retain their configured alias while their pool may
    be stored under the durable ``providers.<key>`` slug or legacy
    ``custom:<name>``. Return that scoped key only when the canonical
    provider/endpoint boundary accepts it; otherwise preserve the normalized
    runtime identity so callers fail closed.
    """
    provider_norm = str(provider or "").strip().lower()
    if not provider_norm:
        return ""

    def _accepts(candidate: str) -> bool:
        return credential_pool_matches_provider(candidate, provider_norm, base_url=base_url)

    try:
        if provider_norm == "custom":
            candidate = get_custom_provider_pool_key(base_url)
            if candidate and _accepts(candidate):
                return str(candidate).strip().lower()
        else:
            # Named/exact custom runtimes are keyed by identity: search the
            # configured candidates by identity before endpoint so a sibling
            # sharing the URL cannot lend its pool.
            for normalized_name, entry in _iter_custom_providers():
                for candidate in _pool_keys_for_custom_entry(normalized_name, entry):
                    if _accepts(candidate):
                        return candidate
    except Exception:
        pass
    return provider_norm
