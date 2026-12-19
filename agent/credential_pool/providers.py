"""Custom endpoint keys, provider matching and pool strategy."""

from __future__ import annotations

from typing import Any, Optional

from agent.credential_pool.entries import (
    CUSTOM_POOL_PREFIX,
    SOURCE_MANUAL,
    STRATEGY_FILL_FIRST,
    SUPPORTED_POOL_STRATEGIES,
    _is_manual_source,
)
from agent.custom_entry_pool import bare_custom_owns_keyed_pool, custom_entry_for_identity
from hermes_cli.auth import (
    BUILTIN_PROVIDER_IDS, PROVIDER_REGISTRY, _load_auth_store, read_credential_pool, uses_single_use_refresh_grants,
)
from providers import get_provider_profile, list_providers

# Providers with an API-key registry row whose runtimes a branch of their own builds (Azure Foundry: an Entra
# ID bearer, a GPT-5 deployment's Responses API, a per-resource URL), apart from the registry API-key rungs
# that pick a separate account's key: an alias of one is no separate account.
_OWN_RUNTIME_PROVIDERS = frozenset({"azure-foundry"})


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


def _pool_keys_for_custom_entry(norm_name: str, entry: dict[str, Any]) -> list[str]:
    """Durable ``providers.<key>`` slug first, then legacy ``custom:<name>``."""
    keys: list[str] = []
    provider_key = _normalize_custom_pool_name(str(entry.get("provider_key") or ""))
    for key in (provider_key, f"{CUSTOM_POOL_PREFIX}{norm_name}" if norm_name else ""):
        normalized = key.strip().lower()
        if normalized and normalized not in keys:
            keys.append(normalized)
    return keys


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
    return _pool_keys_for_custom_entry(*match) if match else []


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
    if not pool_key.startswith(CUSTOM_POOL_PREFIX):
        return None
    suffix = pool_key[len(CUSTOM_POOL_PREFIX):]
    return next((entry for norm_name, entry in _iter_custom_providers() if norm_name == suffix), None)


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
        for normalized_name, entry in _iter_custom_providers():
            if f"{CUSTOM_POOL_PREFIX}{normalized_name}" != pool_provider:
                continue
            aliases = {normalized_name}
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


def _is_provider_id(name: str) -> bool:
    """Whether ``name`` is a provider's own id: a core registry id or a registered profile's name (bundled or a
    user plugin's, like the Labs Copilot plugin's ``copilot``). A user plugin that lists it among its aliases
    never takes it over."""
    return name in BUILTIN_PROVIDER_IDS or any(profile.name == name for profile in list_providers())


def _declared_alias_owner(name: str) -> str:
    """The profile a declared alias ``name`` names (``opencode`` -> ``opencode-zen``); "" for a provider's own id
    (``_is_provider_id``) and for a name no other profile declares."""
    owner = str(getattr(get_provider_profile(name), "name", "") or "").strip().lower()
    return "" if not owner or owner == name or _is_provider_id(name) else owner


def _spelling_owner(name: str) -> tuple[str, bool]:
    """``(pool key, separate account)`` of the spelling ``name`` (see ``registered_pool_owner``)."""
    owner = _declared_alias_owner(name) if name and not name.startswith(CUSTOM_POOL_PREFIX) else ""
    if not owner or owner == "custom" or uses_single_use_refresh_grants(name) or uses_single_use_refresh_grants(owner):
        return name, False
    config = _load_config_safe() or {}
    if custom_entry_for_identity(name, config) is not None or custom_entry_for_identity(owner, config) is not None:
        return name, False
    if getattr(PROVIDER_REGISTRY.get(owner), "auth_type", None) != "api_key" or owner in _OWN_RUNTIME_PROVIDERS:
        return owner, False  # its own login or runtime branch resolves whatever the spelling: one owner
    try:  # this profile's own store: rows the root profile entered are the root's accounts
        own = _load_auth_store().get("credential_pool")
    except OSError:  # binding checks run inside 401/429 recovery: an unreadable store keeps the spelling
        return name, False
    rows = own.get(name) if isinstance(own, dict) else None
    entered = any(isinstance(row, dict) and _is_manual_source(str(row.get("source", SOURCE_MANUAL)))
                  for row in (rows if isinstance(rows, list) else ()))
    return (name, True) if entered else (owner, False)


def registered_pool_owner(provider: Optional[str]) -> str:
    """The pool key holding the credentials of ``provider`` as a session spells it. A declared alias owns its
    profile's pool (``/model`` and fallbacks carry the models.dev id). For a profile whose runtimes the registry
    API-key rungs build, rows the user entered under the alias in this profile's store (``manual`` source, any
    status; ``hermes auth add <alias>`` saves under the canonical name, ``load_pool`` seeds none there) make it a
    separate account that owns its own pool (``_runtime_owner``). Every other name keeps its own pool: a
    provider's own id, the generic ``custom`` profile's aliases, a name a custom endpoint claims or a single-use
    refresh provider's on either side, and any alias while the store is unreadable."""
    return _spelling_owner(str(provider or "").strip().lower())[0]


def _runtime_owner(provider: Optional[str], requested_provider: Optional[str] = None,
                   base_url: Optional[str] = None) -> tuple[str, bool]:
    """``(pool key, separate account)`` of a runtime, from one evaluation of the spelling its session entered:
    the alias the resolver keeps in ``requested_provider`` while it is a separate account of this very provider,
    else the provider, keyed as ``resolve_runtime_pool_key`` keys it."""
    prov = str(provider or "").strip().lower()
    requested = str(requested_provider or "").strip().lower()
    profile = get_provider_profile(requested) if requested and requested != prov else None
    alias, separate = _spelling_owner(requested) if profile is not None and profile.name == prov else ("", False)
    spelling = requested if separate else prov
    custom = _custom_runtime_pool_key(spelling, base_url) if spelling else ""
    if custom:
        return custom, _spelling_owner(custom)[1]
    return (alias, separate) if separate else _spelling_owner(spelling)


def runtime_pool_owner(provider: Optional[str], requested_provider: Optional[str] = None,
                       base_url: Optional[str] = None) -> str:
    """The pool key holding a runtime's credentials (``_runtime_owner``)."""
    return _runtime_owner(provider, requested_provider, base_url)[0]


def account_spelling(provider: Optional[str], requested_provider: Optional[str]) -> Optional[str]:
    """``requested_provider`` while it names a separate account of ``provider`` (``_runtime_owner``), else None (the
    caller keeps its own identity). A delegated child carries it as its ``requested_provider`` beside the canonical
    ``provider``, so it leases that account's rows."""
    key, separate = _runtime_owner(provider, requested_provider)
    return key if separate else None


def resolve_runtime_pool_key(provider: Optional[str], base_url: Optional[str]) -> str:
    """Resolve the credential-pool key for a runtime provider identity.

    Named custom runtimes retain their configured alias while their pool may
    be stored under the durable ``providers.<key>`` slug or legacy
    ``custom:<name>``. Return that scoped key only when the canonical
    provider/endpoint boundary accepts it; otherwise the key the runtime's
    spelling owns (``registered_pool_owner``), so callers fail closed.
    """
    provider_norm = str(provider or "").strip().lower()
    if not provider_norm:
        return ""
    return _custom_runtime_pool_key(provider_norm, base_url) or registered_pool_owner(provider_norm)


def _custom_runtime_pool_key(provider_norm: str, base_url: Optional[str]) -> str:
    """The scoped key ``resolve_runtime_pool_key`` returns for a named custom runtime, else ""."""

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
    except Exception:  # health: allow BLE001 S110 -- main's resolve_runtime_pool_key boundary: no scoped key then
        pass
    return ""
