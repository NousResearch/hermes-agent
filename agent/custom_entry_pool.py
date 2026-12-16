"""Credential ownership for ``providers:`` entries whose pool slug is also a built-in's pool id.

``providers.deepseek`` pools under the slug ``deepseek``, which ``load_pool`` also seeds from the
built-in DeepSeek provider's env vars and auth files. Those rows are the built-in's accounts. Every
acquisition of a pool for the custom entry's runtime (main, frozen and auxiliary resolution, a
URL-matched bare ``custom`` route, restoring the primary after a fallback, a delegated child's pool)
takes the entry-scoped view from here, so the built-in's account never stands in for the entry's
declared credential, and no pooled key leaves the origin it was entered for (#130410). The
built-in provider itself still loads, and persists, the whole pool.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_DECLARED_CREDENTIAL_KEYS = ("api_key", "key_env", "api_key_env", "key_cmd")
# The ``_primary_runtime`` field holding the owning entry's provenance (``runtime_entry_owner``).
SNAPSHOT_OWNER_KEY = "custom_entry"


def entry_declares_credential(entry: Any) -> bool:
    """Whether a custom entry names its own credential (``api_key`` / ``key_env`` / ``key_cmd``). A
    snapshot's provenance carries the verdict itself, since it never copies an inline secret."""
    if isinstance(entry, dict) and "declares_credential" in entry:
        return bool(entry["declares_credential"])
    return isinstance(entry, dict) and any(str(entry.get(k) or "").strip() for k in _DECLARED_CREDENTIAL_KEYS)


def row_owned_by_entry(row: Any, entry: Any) -> bool:
    """Ownership by provenance: ``hermes auth add`` (manual) rows, and rows seeded from the entry's
    own ``key_env``. Rows the built-in seeded from its registry env vars or auth files are foreign."""
    from agent.credential_pool import _is_manual_source
    source = str(getattr(row, "source", "") or "").strip()
    own_env = {f"env:{name}" for name in (str(entry.get(k) or "").strip() for k in ("key_env", "api_key_env")) if name}
    return _is_manual_source(source) or source in own_env


def entry_scoped_pool(
    pool: Any, pool_key: str, entry: Optional[dict[str, Any]], base_url: Optional[str] = None,
    *, api_mode: Optional[str] = None,
) -> Any:
    """The rows of ``pool`` the custom ``entry`` may send to ``base_url`` (default: the entry's own
    address). Every acquisition of a custom entry's pool goes through here.

    Ownership: a pool the entry shares with a same-named built-in yields only the entry's rows when
    the entry declares a credential. Origin binding: a row is kept only when it is one the entry
    re-seeds from its current config (``env:<its key_env>``, ``config:<its name>``,
    ``model_config``) or it recorded the same origin (scheme/host/port) as ``base_url``, so no key
    entered for one host, nor a built-in's seeded account, follows the entry to another host. A
    manual row that recorded no address is bound to the entry's current one first when the pool is
    the entry's alone (see ``bind_unrecorded_rows``); in a built-in's pool it keeps the built-in's
    own address (``recorded_address``); any other row without one is dropped.

    The pool itself when every row is kept, else a view sharing its rows and token baselines
    (persisting it merges into the stored pool under its lock), None when nothing is left.
    """
    from agent.credential_pool import CUSTOM_POOL_PREFIX, CredentialPool
    if pool is None or not isinstance(entry, dict):
        return pool
    target = str(base_url or entry.get("base_url") or "").strip()
    shared = custom_pool_is_shared(pool_key)
    if not shared:
        bind_unrecorded_rows(pool, str(entry.get("base_url") or "").strip())
    whole = str(pool_key or "").startswith(CUSTOM_POOL_PREFIX) or not entry_declares_credential(entry)
    own = _own_seeded_sources(entry)
    rows = pool.entries()
    kept = [row for row in rows if (whole or row_owned_by_entry(row, entry))
            and _row_serves(row, own, target, pool.provider, entry=entry, shared=shared, api_mode=api_mode)]
    if len(kept) == len(rows):
        return pool
    if not kept:
        _warn_withheld_builtin_key(pool_key, entry, rows, target)
        return None
    view = CredentialPool(pool.provider, kept)
    view._persisted_token_pairs = pool._persisted_token_pairs
    return view


_WARNED_WITHHELD: set[tuple[str, str, str]] = set()
_WARNED_LOCK = threading.Lock()


def _warn_withheld_builtin_key(pool_key: str, entry: dict[str, Any], rows: list[Any], target: str) -> None:
    """Log once per profile home per entry when a key-less entry goes keyless because the
    same-named built-in's keys are bound to another host: before #130410 the entry sent them, so the
    change must not surface only as the endpoint's 401. Keyed by home so one process serving several
    profiles warns each of them. Names the variables and the remedy, never a secret."""
    from hermes_constants import hermes_home_key
    from utils import base_url_hostname, same_base_url_origin
    builtin = builtin_pool_address(pool_key)
    if builtin is None or entry_declares_credential(entry) or not rows or not target:
        return
    name = str(entry.get("name") or pool_key)
    seen = (hermes_home_key(), pool_key, name)
    with _WARNED_LOCK:
        if seen in _WARNED_WITHHELD:
            return
        _WARNED_WITHHELD.add(seen)
    env_vars = sorted({src[4:] for src in (str(getattr(r, "source", "") or "") for r in rows) if src.startswith("env:")})
    remedy = (f"set `key_env: {env_vars[0]}` on providers.{name}" if env_vars else
              f"add the endpoint's key with `hermes auth add {pool_key}` while providers.{name} is configured")
    where = (f"the built-in {pool_key} provider's own host, but its stored credentials were recorded for another host"
             if builtin and same_base_url_origin(builtin, target)
             else f"a host other than the built-in {pool_key} provider's own")
    logger.warning(
        "providers.%s points at %s (%s) and declares no key: the built-in's credentials%s are only sent to "
        "the host they were recorded for, so this endpoint gets no key. To send one here, %s.",
        name, base_url_hostname(target) or target, where,
        f" ({', '.join(env_vars)})" if env_vars else "", remedy)


def _own_seeded_sources(entry: dict[str, Any]) -> set[str]:
    """Sources ``load_pool`` re-seeds from the entry's current config: they carry whatever key the
    entry holds now (an origin move strips it), never one recorded for an earlier address."""
    envs = {f"env:{name}" for name in (str(entry.get(k) or "").strip() for k in ("key_env", "api_key_env")) if name}
    return envs | {f"config:{str(entry.get('name') or '').strip()}", "model_config"}


def _distinct_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate literally identical normalized config entries (preserving order).
    Uses native Python equality rather than ``json.dumps(..., sort_keys=True)`` so valid YAML
    nested mappings with mixed int/str keys (e.g. ``extra_body.logit_bias``) never raise TypeError."""
    unique: list[dict[str, Any]] = []
    for entry in entries:
        if not any(existing == entry for existing in unique):
            unique.append(entry)
    return unique


def raw_custom_pool_owners(pool_key: str, config: Optional[dict] = None) -> list[dict[str, Any]]:
    """Distinct raw (pre-deduplication) custom entries whose pool-key candidates include ``pool_key``.
    Checks actual ``_pool_keys_for_custom_entry`` membership (catching ``providers['custom:corp']``
    colliding with ``providers.second.name='Corp'``) and collapses literal duplicate copies."""
    from agent.credential_pool import _load_config_safe, _normalize_custom_pool_name, _pool_keys_for_custom_entry
    key = str(pool_key or "").strip().lower()
    if not key:
        return []
    if config is None:
        config = _load_config_safe()
    if not isinstance(config, dict):
        return []
    try:
        from hermes_cli.config_providers import _normalize_custom_provider_entry, providers_dict_to_custom_providers
        raw_legacy = config.get("custom_providers")
        raw_entries = [_normalize_custom_provider_entry(e) for e in (raw_legacy if isinstance(raw_legacy, list) else [])]
        raw_entries += providers_dict_to_custom_providers(config.get("providers"))
    except (ImportError, TypeError, ValueError, AttributeError):
        return []
    return _distinct_entries([
        entry for entry in raw_entries
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
        and key in _pool_keys_for_custom_entry(_normalize_custom_pool_name(entry["name"]), entry)
    ])


def unique_custom_pool_owner(pool_key: str, config: Optional[dict] = None) -> Optional[dict[str, Any]]:
    """The unique custom entry owning ``custom:<name>``, or None if absent/ambiguous.
    Checks raw pool-key candidates pre-dedup so ``providers.<key>`` + legacy ``custom_providers``
    or ``providers['custom:corp']`` + ``providers.second.name='Corp'`` never auto-seed."""
    from agent.credential_pool.providers import CUSTOM_POOL_PREFIX, _iter_custom_providers, _pool_keys_for_custom_entry
    key = str(pool_key or "").strip().lower()
    if not key.startswith(CUSTOM_POOL_PREFIX):
        return None
    if len(raw_custom_pool_owners(key, config)) > 1:
        return None
    iter_entries = list(_iter_custom_providers(config))
    if len(_distinct_entries([e for n, e in iter_entries if key in _pool_keys_for_custom_entry(n, e)])) > 1:
        return None
    target_name = key[len(CUSTOM_POOL_PREFIX):]
    matches = _distinct_entries([entry for norm_name, entry in iter_entries if norm_name == target_name])
    return matches[0] if len(matches) == 1 else None


def custom_pool_is_shared(pool_key: str, config: Optional[dict] = None) -> bool:
    """True when >1 distinct custom entry maps to ``pool_key`` via ``_pool_keys_for_custom_entry``."""
    from agent.credential_pool.providers import _iter_custom_providers, _pool_keys_for_custom_entry
    key = str(pool_key or "").strip().lower()
    if not key:
        return False
    if len(raw_custom_pool_owners(key, config)) > 1:
        return True
    iter_matches = [
        entry for norm_name, entry in _iter_custom_providers(config)
        if key in _pool_keys_for_custom_entry(norm_name, entry)
    ]
    return len(_distinct_entries(iter_matches)) > 1


def _row_serves(
    row: Any, own_sources: set[str], target: str, pool_key: str,
    *, entry: Optional[dict[str, Any]] = None, shared: bool = False, api_mode: Optional[str] = None,
) -> bool:
    from utils import same_base_url_origin
    source = str(getattr(row, "source", "") or "").strip()
    url = recorded_address(row, pool_key)
    if shared:
        # Shared pool (>1 distinct owner): never serve ambiguous config:* / model_config rows or
        # unrecorded manual rows, and require the exact route/wire match that rotation enforces in
        # pool_entry_serves_endpoint (using the selected owner's OpenCode family and active mode).
        if source.startswith("config:") or source == "model_config" or not (url and target):
            return False
        from hermes_cli.route_identity import normalize_route_base_url
        from hermes_cli.runtime_provider_custom import _custom_entry_opencode_family
        allow_oc = not isinstance(entry, dict) or not (entry.get("api_mode") or entry.get("transport"))
        if not allow_oc:
            return normalize_route_base_url(target) == normalize_route_base_url(url)
        family = _custom_entry_opencode_family(entry, url, getattr(row, "provider", ""), pool_key)
        if api_mode:
            entry_prov = family or str(getattr(row, "provider", "") or pool_key)
            return resolve_pool_entry_swap_url(
                url, target, active_api_mode=api_mode, provider_name=entry_prov,
                owner_entry=entry if isinstance(entry, dict) else None,
            ) is not None
        hint = family or str((entry.get("provider_key") or entry.get("name") or "") if isinstance(entry, dict) else pool_key)
        return same_custom_pool_endpoint(
            normalize_route_base_url(target), normalize_route_base_url(url),
            provider_name=hint, allow_opencode=True,
        )
    if source in own_sources:
        if (source.startswith("config:") or source == "model_config") and url and target:
            return same_base_url_origin(url, target)
        return True
    return bool(url and target) and same_base_url_origin(url, target)


def builtin_pool_address(pool_key: Optional[str]) -> Optional[str]:
    """The built-in provider's own address when ``pool_key`` is a built-in's pool id, which a
    same-keyed ``providers:`` entry shares (``""`` when the built-in has none); None when the pool
    belongs to a custom entry alone (``custom:<name>``, or a slug no built-in owns)."""
    from agent.credential_pool import CUSTOM_POOL_PREFIX
    key = str(pool_key or "").strip().lower()
    if not key or key.startswith(CUSTOM_POOL_PREFIX):
        return None
    if key == "openrouter":
        from hermes_constants import OPENROUTER_BASE_URL
        return OPENROUTER_BASE_URL
    from hermes_cli.auth import PROVIDER_REGISTRY
    pconfig = PROVIDER_REGISTRY.get(key)
    return str(pconfig.inference_base_url or "") if pconfig else None


def recorded_address(row: Any, pool_key: Optional[str]) -> str:
    """The address ``row``'s key was entered for: its recorded ``base_url``, else, in a built-in's
    pool, the built-in's own address (where the built-in route sends an unrecorded row)."""
    return str(getattr(row, "base_url", "") or "").strip() or (builtin_pool_address(pool_key) or "")


def bind_unrecorded_rows(pool: Any, base_url: str) -> list[Any]:
    """Record ``base_url`` on the pool's manual rows that recorded no address (``hermes auth add``
    and dashboard rows written before writers recorded one): the key was entered while the entry
    pointed there. Persisted once when the active store owns the rows, so a later edit of the
    entry's address leaves them behind. Only a pool the entry owns alone is bound: a built-in's
    pool (shared with a same-keyed entry) keeps the built-in's address for its rows, or the
    built-in route would follow the entry's host. Returns the rows it bound."""
    from dataclasses import replace

    from agent.credential_pool import CredentialPool, _is_manual_source, _profile_owns_pool_provider
    if (not isinstance(pool, CredentialPool) or not base_url
            or builtin_pool_address(pool.provider) is not None
            or custom_pool_is_shared(pool.provider)):
        return []
    unbound = [row for row in pool.entries()
               if _is_manual_source(str(row.source or "")) and not str(row.base_url or "").strip()]
    for row in unbound:
        pool._replace_entry(row, replace(row, base_url=base_url.rstrip("/")))
    if unbound and _profile_owns_pool_provider(pool.provider):
        pool._persist()
    return unbound


def _entries_for_identity(ident: str, *, exact_key_only: bool = False) -> list[dict[str, Any]]:
    """Configured custom entries named by *ident* without URL-matching recursion.
    With *exact_key_only*, returns only entries whose ``provider_key`` matches *ident* (both bare
    ``slug`` and ``custom:slug``); otherwise falls back to display-name aliases."""
    from agent.credential_pool import providers as cp
    from hermes_cli.runtime_provider_custom import named_custom_provider_config_path
    name = ident.strip().lower()
    if not name or name in {"auto", "custom", "main"}:
        return []
    config = cp._load_config_safe() or {}
    if not name.startswith(cp.CUSTOM_POOL_PREFIX):
        path = named_custom_provider_config_path(name, config)
        if path is None:
            return []
        if path[0] == "providers":
            key = cp._normalize_custom_pool_name(str(path[1]))
            return [
                e for _, e in all_custom_provider_pairs(config)
                if cp._normalize_custom_pool_name(str(e.get("provider_key") or "")) == key
            ]
        if exact_key_only:
            return []
    aliases = cp._requested_custom_name_aliases(name)
    if not aliases:
        return []
    pairs = all_custom_provider_pairs(config)
    exact = [
        e for _, e in pairs
        if (pk := str(e.get("provider_key") or "").strip())
        and (aliases & cp._requested_custom_name_aliases(pk))
    ]
    if exact_key_only:
        return exact
    if exact:
        return exact
    return [e for n, e in pairs if aliases & cp._custom_entry_name_aliases(n, e)]


def _entry_has_explicit_transport(entry: Optional[dict[str, Any]]) -> bool:
    """Whether *entry* declared an explicit ``api_mode``/``transport`` (strict URL binding)."""
    return isinstance(entry, dict) and bool(str(entry.get("api_mode") or entry.get("transport") or "").strip())


def active_route_owner(agent: Any) -> Optional[dict[str, Any]]:
    """Frozen custom-entry owner captured when *agent*'s active route was established (init,
    ``switch_model``, or ``bind_route_entry``), or None for built-ins / unbound test doubles.
    Keeps running routes immune to live ``config.yaml`` edits flipping strict/auto transport."""
    from hermes_cli.route_identity import normalize_route_base_url
    if getattr(agent, "_fallback_activated", False):
        fb = getattr(agent, "_fallback_custom_owner", None)
        return fb if isinstance(fb, dict) else None
    primary = getattr(agent, "_primary_runtime", None)
    if not isinstance(primary, dict):
        return None
    owner = primary.get(SNAPSHOT_OWNER_KEY)
    if not isinstance(owner, dict):
        return None
    if (
        str(primary.get("provider") or "").strip().lower() != str(getattr(agent, "provider", "") or "").strip().lower()
        or str(primary.get("requested_provider") or "").strip().lower() != str(getattr(agent, "requested_provider", "") or "").strip().lower()
        or str(primary.get("api_mode") or "") != str(getattr(agent, "api_mode", "") or "")
        or normalize_route_base_url(primary.get("base_url") or "") != normalize_route_base_url(getattr(agent, "base_url", "") or "")
    ):
        return None
    return owner


def _ordered_route_identities(
    requested_provider: Optional[str], pool_provider: Optional[str], *extra: Optional[str],
) -> list[str]:
    """Order route identity hints so a durable non-``custom:`` pool slug precedes a display-name
    alias, while an explicit ``requested_provider`` precedes a shared ``custom:<display>`` pool."""
    req = str(requested_provider or "").strip()
    pool = str(pool_provider or "").strip()
    if pool and not pool.lower().startswith("custom:"):
        raw = (pool, req, *extra)
    else:
        raw = (req, pool, *extra)
    return list(dict.fromkeys(s for item in raw if isinstance(item, str) and (s := item.strip())))


def _owner_for_endpoint_urls(
    entry_url: str, active_base_url: str, *identities: Optional[str],
    api_mode: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Configured custom entry named by *identities* ONLY when BOTH *entry_url* and
    *active_base_url* match that entry's own configured endpoint in *api_mode* (or under an
    OpenCode wire normalization when *api_mode* is None / ``codex_app_server``). Checks exact
    ``provider_key`` matches across all *identities* before display-name aliases so a shared
    ``custom:<display>`` pool row never shadows an explicitly requested ``custom:<key>``."""
    from hermes_cli.models import normalize_opencode_base_url
    from hermes_cli.route_identity import normalize_route_base_url
    from hermes_cli.runtime_provider_custom import _custom_entry_opencode_family
    urls = [u for u in (entry_url, active_base_url) if isinstance(u, str) and u.strip()]
    if not urls:
        return None
    url_norms = {normalize_route_base_url(u) for u in urls}
    modes = (
        (api_mode,)
        if api_mode in {"anthropic_messages", "chat_completions", "codex_responses"}
        else ("chat_completions", "anthropic_messages")
    )
    cleaned = [s for i in identities if isinstance(i, str) and (s := i.strip())]
    for exact_key_only in (True, False):
        for ident in cleaned:
            for entry in _entries_for_identity(ident, exact_key_only=exact_key_only):
                cfg_url = str(entry.get("base_url") or "").strip()
                if not cfg_url:
                    continue
                if url_norms <= {normalize_route_base_url(cfg_url)}:
                    return entry
                family = _custom_entry_opencode_family(entry, cfg_url, ident)
                if family is not None and any(
                    all(
                        normalize_route_base_url(normalize_opencode_base_url(family, m, u))
                        == normalize_route_base_url(normalize_opencode_base_url(family, m, cfg_url))
                        for u in urls
                    )
                    for m in modes
                ):
                    return entry
    return None


def resolve_pool_entry_swap_url(
    entry_url: Any, active_base_url: Any, *, active_api_mode: str = "", provider_name: str = "",
    extra_identities: tuple[Optional[str], ...] = (),
    owner_entry: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """Target URL when swapping a pool row onto ``(active_base_url, active_api_mode)``, or
    ``None`` when the row does not serve the active route. Single source of truth for admission
    checks and ``_swap_credential``: explicit transport requires exact URL binding, while automatic
    OpenCode routes normalize ``/v1`` consistently. Live agents supply :func:`active_route_owner`
    so live ``config.yaml`` edits never flip an active route between strict and auto."""
    if not isinstance(active_base_url, str) or not active_base_url:
        return entry_url.rstrip("/") if isinstance(entry_url, str) else entry_url
    if not isinstance(entry_url, str) or not entry_url:
        return active_base_url.rstrip("/")
    from hermes_cli.models import normalize_opencode_base_url
    from hermes_cli.route_identity import normalize_route_base_url
    from hermes_cli.runtime_provider_custom import _custom_entry_opencode_family
    entry_norm = normalize_route_base_url(entry_url)
    active_norm = normalize_route_base_url(active_base_url)
    if entry_norm == active_norm:
        return entry_url.rstrip("/")
    if active_api_mode not in {"anthropic_messages", "chat_completions", "codex_responses", "codex_app_server"}:
        return None
    identities = (provider_name, *extra_identities)
    owner = owner_entry if owner_entry is not None else _owner_for_endpoint_urls(
        entry_url, active_base_url, *identities, api_mode=active_api_mode,
    )
    if _entry_has_explicit_transport(owner):
        return None
    family = _custom_entry_opencode_family(owner, entry_url, *identities)
    if family is None:
        return None
    if active_api_mode == "codex_app_server":
        allowed = {
            normalize_route_base_url(normalize_opencode_base_url(family, mode, entry_url))
            for mode in ("chat_completions", "anthropic_messages")
        }
        return active_base_url.rstrip("/") if active_norm in allowed else None
    shaped = normalize_opencode_base_url(family, active_api_mode, entry_url)
    return shaped if normalize_route_base_url(shaped) == active_norm else None


def entry_is_owner_env_row(
    entry: Any, owner: Optional[dict[str, Any]], active_base_url: Optional[str] = None,
) -> bool:
    """Whether *entry* is the ``env:<key_env>`` row seeded from *owner*'s own declared ``key_env``.
    When a custom entry shares a built-in slug (e.g. ``providers.deepseek``), ``load_pool`` stamps
    the built-in's URL onto that env row; both admission and ``_swap_credential`` must recognize it
    as belonging to *owner*'s endpoint and keep the active URL instead of moving the SDK host."""
    if not isinstance(owner, dict):
        return False
    src = str(getattr(entry, "source", "") or "").strip()
    if not (src.startswith("env:") and src in _own_seeded_sources(owner)):
        return False
    cfg_url = str(owner.get("base_url") or "").strip()
    if cfg_url and isinstance(active_base_url, str) and active_base_url.strip():
        from utils import same_base_url_origin
        return same_base_url_origin(cfg_url, active_base_url)
    return True


def should_reload_primary_pool(agent: Any, pool: Any, matches_primary: Any) -> bool:
    """Whether ``_rebind_primary_credential_pool`` should clear and reload the primary pool.
    Reload on a mismatched fallback pool, or when a pool-less fallback cleared a primary that
    started with a pool — never when the primary started without one (e.g. an explicit launch key)."""
    if pool is None:
        rt = getattr(agent, "_primary_runtime", None)
        return bool(isinstance(rt, dict) and rt.get("has_credential_pool"))
    pool_provider = str(getattr(pool, "provider", "") or "").strip().lower()
    return bool(pool_provider and not matches_primary(pool))


def select_pool_for_agent(pool: Any, agent: Any, *, model: Optional[str] = None) -> Any:
    """Select an entry from *pool* for *agent*'s active route; for a real ``CredentialPool``
    bound to a frozen custom owner, filters by ``(agent.base_url, agent.api_mode, owner)`` so
    primary restore honors the snapshot's strict/auto binding instead of live ``config.yaml``."""
    if pool is None or not pool.has_available(model=model):
        return None
    from agent.credential_pool import CredentialPool
    owner = active_route_owner(agent)
    if isinstance(pool, CredentialPool):
        if isinstance(owner, dict):
            return pool.select(
                model=model,
                endpoint_url=getattr(agent, "base_url", None),
                api_mode=getattr(agent, "api_mode", None),
                owner_entry=owner,
            )
        return pool.select(model=model, endpoint_url=getattr(agent, "base_url", None) or None)
    return pool.select(model=model)


def pool_entry_serves_endpoint(
    entry: Any, base_url: Any, *, api_mode: Optional[str] = None, provider_name: Optional[str] = None,
    owner_entry: Optional[dict[str, Any]] = None,
) -> bool:
    """Whether a pooled credential entry serves ``(base_url, api_mode)``. With ``api_mode``
    known (active agent rotation or cold custom-pool pick), delegates to
    :func:`resolve_pool_entry_swap_url` so admission and ``_swap_credential`` agree on the active
    route; without ``api_mode``, checks ``same_custom_pool_endpoint`` honoring explicit transport."""
    if not isinstance(base_url, str) or not base_url:
        return True
    if entry_is_owner_env_row(entry, owner_entry, base_url):
        return True
    entry_url = getattr(entry, "runtime_base_url", None) or getattr(entry, "base_url", None)
    if not isinstance(entry_url, str) or not entry_url:
        return True
    entry_prov = str(getattr(entry, "provider", "") or "")
    ordered = _ordered_route_identities(provider_name, entry_prov)
    first, rest = (ordered[0], tuple(ordered[1:])) if ordered else ("", ())
    if api_mode:
        return resolve_pool_entry_swap_url(
            entry_url, base_url, active_api_mode=api_mode,
            provider_name=first, extra_identities=rest, owner_entry=owner_entry,
        ) is not None
    from hermes_cli.route_identity import normalize_route_base_url
    from hermes_cli.runtime_provider_custom import _custom_entry_opencode_family
    owner = owner_entry if owner_entry is not None else _owner_for_endpoint_urls(
        entry_url, base_url, *ordered, api_mode=None,
    )
    if _entry_has_explicit_transport(owner):
        return normalize_route_base_url(base_url) == normalize_route_base_url(entry_url)
    hint = _custom_entry_opencode_family(owner, entry_url, *ordered) or entry_prov
    return same_custom_pool_endpoint(
        normalize_route_base_url(base_url), normalize_route_base_url(entry_url),
        provider_name=hint, allow_opencode=True,
    )


def pool_matches_owner_endpoint(
    pool_provider: str, provider_norm: str, base_url: str, owner_entry: dict[str, Any],
    *, api_mode: Optional[str] = None,
) -> bool:
    """Match *pool_provider* against a live agent's frozen :func:`active_route_owner` entry so
    live ``config.yaml`` edits do not falsely reject the running agent's own pool."""
    from agent.credential_pool import providers as cp
    norm_name = str(owner_entry.get("name") or "").strip()
    allowed = {k.strip().lower() for k in cp._pool_keys_for_custom_entry(norm_name, owner_entry) if k}
    if pool_provider not in allowed:
        return False
    configured_url = cp._norm_url(owner_entry.get("base_url"))
    runtime_url = cp._norm_url(base_url)
    if not configured_url or not runtime_url:
        return False
    if provider_norm != "custom":
        pk = cp._normalize_custom_pool_name(str(owner_entry.get("provider_key") or ""))
        aliases = cp._custom_entry_name_aliases(norm_name, owner_entry)
        aliases |= {f"{cp.CUSTOM_POOL_PREFIX}{k}" for k in (norm_name, pk) if k}
        if not (cp._requested_custom_name_aliases(provider_norm) & aliases):
            return False
    return custom_pool_endpoint_matches(
        runtime_url, configured_url, entry=owner_entry,
        provider_name=str(owner_entry.get("provider_key") or norm_name or ""),
        api_mode=api_mode,
    )


def custom_pool_endpoint_matches(
    runtime_url: str, configured_url: str, *, entry: dict[str, Any], provider_name: str = "",
    api_mode: Optional[str] = None,
) -> bool:
    """Match a runtime ``(runtime_url, api_mode)`` against a configured custom entry's URL.
    When ``api_mode`` is known (an active agent), match against the active route via
    :func:`resolve_pool_entry_swap_url` so live transport-only config edits do not break rotation."""
    if api_mode:
        return resolve_pool_entry_swap_url(
            configured_url, runtime_url, active_api_mode=api_mode,
            provider_name=provider_name, owner_entry=entry,
        ) is not None
    from hermes_cli.runtime_provider_custom import _custom_entry_opencode_family
    hint = _custom_entry_opencode_family(entry, configured_url, provider_name) or provider_name
    return same_custom_pool_endpoint(
        runtime_url, configured_url, provider_name=hint,
        allow_opencode=not (entry.get("api_mode") or entry.get("transport")),
    )


def same_custom_pool_endpoint(
    runtime_url: str, configured_url: str, *, provider_name: str = "", allow_opencode: bool = True,
) -> bool:
    """Whether *runtime_url* targets the same custom endpoint as *configured_url*, allowing
    OpenCode-family ``/v1`` strip/re-add between ``anthropic_messages`` and OpenAI wires when
    *allow_opencode* is set (official ``opencode.ai`` hosts, or a named ``opencode-go`` /
    ``opencode-zen`` entry without an explicit transport)."""
    if not runtime_url or not configured_url:
        return False
    if runtime_url == configured_url:
        return True
    if not allow_opencode:
        return False
    from hermes_cli.models import normalize_opencode_base_url
    from hermes_cli.route_identity import normalize_route_base_url
    from hermes_cli.runtime_provider_custom import _opencode_family_for_custom
    hint = str(provider_name or "").strip()
    if hint.lower().startswith("custom:"):
        hint = hint[len("custom:"):].strip()
    family = _opencode_family_for_custom(hint, configured_url)
    if family is None:
        return False
    return normalize_route_base_url(runtime_url) in {
        normalize_route_base_url(normalize_opencode_base_url(family, mode, configured_url))
        for mode in ("chat_completions", "anthropic_messages")
    }


def _pair_serves_url(
    pair: tuple[str, dict[str, Any]], url: str, *, api_mode: Optional[str] = None,
) -> bool:
    """Whether ``(normalized_name, entry)`` serves normalized endpoint ``(url, api_mode)``."""
    from agent.credential_pool import providers as cp
    from hermes_cli.runtime_provider_custom import _custom_entry_opencode_family
    norm_name, entry = pair
    entry_url = cp._norm_url(entry.get("base_url"))
    if not entry_url:
        return True
    if api_mode:
        provider_hint = str(entry.get("provider_key") or norm_name or "")
        return custom_pool_endpoint_matches(
            url, entry_url, entry=entry, provider_name=provider_hint, api_mode=api_mode,
        )
    allow_oc = not (entry.get("api_mode") or entry.get("transport"))
    hint = _custom_entry_opencode_family(entry, entry_url, norm_name) or str(entry.get("provider_key") or norm_name or "")
    return same_custom_pool_endpoint(url, entry_url, provider_name=hint, allow_opencode=allow_oc)


def _entry_serves_http_mode(
    pair: tuple[str, dict[str, Any]], url: str, api_mode: str,
) -> bool:
    """Whether *pair* natively speaks HTTP wire *api_mode* at normalized *url*: explicit
    ``api_mode``/``transport`` matches *api_mode*, else OpenCode family normalizes to *url*,
    else URL-detected/default HTTP mode matches *api_mode*."""
    from agent.credential_pool import providers as cp
    from hermes_cli import runtime_provider as rp
    from hermes_cli.runtime_provider_custom import _custom_entry_opencode_family
    norm_name, entry = pair
    entry_url = cp._norm_url(entry.get("base_url"))
    if not entry_url:
        return False
    raw_explicit = str(entry.get("api_mode") or entry.get("transport") or "").strip()
    explicit = (rp._parse_api_mode(raw_explicit) or raw_explicit) if raw_explicit else ""
    if explicit:
        return entry_url == url and explicit == api_mode
    family = _custom_entry_opencode_family(entry, entry_url, norm_name)
    if family is not None:
        return resolve_pool_entry_swap_url(
            entry_url, url, active_api_mode=api_mode, provider_name=family, owner_entry=entry,
        ) is not None
    default_mode = rp._detect_api_mode_for_url(entry_url) or "chat_completions"
    return entry_url == url and default_mode == api_mode


def _pick_url_match(
    candidates: list[tuple[str, dict[str, Any]]], url: str, *, api_mode: Optional[str] = None,
) -> Optional[tuple[str, dict[str, Any]]]:
    """Select from *candidates* serving *url*: exact URL match before OpenCode ``/v1``
    equivalence; when an HTTP *api_mode* is known, prefer the first exact-URL entry in config
    order that natively serves *api_mode* (preserving named-resolver YAML order between
    equivalent explicit and implicit entries), else an OpenCode entry serving ``(url, api_mode)``,
    before falling back to a conflicting exact-URL entry (live transport-only config edit)."""
    from agent.credential_pool import providers as cp
    exact = [(n, e) for n, e in candidates if url and cp._norm_url(e.get("base_url")) == url]
    if exact:
        if api_mode and api_mode != "codex_app_server":
            exact_hit = next(
                (pair for pair in exact if _entry_serves_http_mode(pair, url, api_mode)),
                None,
            )
            if exact_hit is not None:
                return exact_hit
            oc_hit = next(
                (pair for pair in candidates
                 if pair not in exact and _entry_serves_http_mode(pair, url, api_mode)),
                None,
            )
            if oc_hit is not None:
                return oc_hit
        return exact[0]
    return next((pair for pair in candidates if _pair_serves_url(pair, url, api_mode=api_mode)), None)


def custom_entry_for_endpoint(
    base_url: Optional[str], provider_name: Optional[str] = None, config: Optional[dict] = None,
    *, api_mode: Optional[str] = None,
) -> Optional[tuple[str, dict[str, Any]]]:
    """``(normalized_name, entry)`` of the configured custom entry that owns ``base_url``: by name
    first (exact ``provider_key`` is unique and never lends its pool to another URL; when multiple
    entries share only a display name, prefer exact URL match before OpenCode ``/v1`` equivalent),
    else :func:`bare_custom_owner` (preserving model-block credential ownership) and OpenCode ``/v1``
    equivalent fallback. ``config`` is a frozen route's config, whose entry owns the endpoint even
    after a live edit."""
    from agent.credential_pool import providers as cp
    if not base_url:
        return None
    url = cp._norm_url(base_url)
    aliases = cp._requested_custom_name_aliases(provider_name) if provider_name else set()
    if aliases:
        pairs = all_custom_provider_pairs(config)
        exact_key = next(
            ((n, e) for n, e in pairs
             if (pk := str(e.get("provider_key") or "").strip())
             and (aliases & cp._requested_custom_name_aliases(pk))),
            None,
        )
        if exact_key is not None:
            return exact_key if _pair_serves_url(exact_key, url, api_mode=api_mode) else None
        name_matches = [(n, e) for n, e in pairs if aliases & cp._custom_entry_name_aliases(n, e)]
        if name_matches:
            return _pick_url_match(name_matches, url, api_mode=api_mode)
    if (bare := bare_custom_owner(url, config)) is not None:
        return bare
    if bare_custom_withheld(url, config):
        return None
    entries = list(cp._iter_custom_providers(config))
    return _pick_url_match(entries, url, api_mode=api_mode)


def bare_custom_owner(base_url: Optional[str], config: Optional[dict] = None) -> Optional[tuple[str, dict[str, Any]]]:
    """``(normalized_name, entry)`` that owns ``base_url`` for a bare ``custom`` route, which names no
    entry. When the ``provider: custom`` model block on this URL declares its own key, the owner is
    the first same-URL entry holding that key, else the first that declares none (it may share the
    model's, #100413), else no entry: a same-URL entry with another key is another account, so it
    neither receives the model's key nor lends its own. Otherwise the first entry on the URL.
    Seeding, resolution, the pool gates, restore and delegation all take the owner from here."""
    from agent.credential_pool import providers as cp
    url = cp._norm_url(base_url)
    if config is None:
        config = cp._load_config_safe() or {}
    same_url = [(n, e) for n, e in cp._iter_custom_providers(config) if url and cp._norm_url(e.get("base_url")) == url]
    model_key = _model_block_credential(config, url)
    if not same_url or model_key is None:
        return same_url[0] if same_url else None
    return next((m for m in same_url if _entry_holds_credential(m[1], *model_key)), None) or next(
        (m for m in same_url if not entry_declares_credential(m[1])), None)


def bare_custom_key_owner(base_url: Optional[str], config: Optional[dict] = None
                          ) -> tuple[bool, Optional[tuple[str, dict[str, Any]]]]:
    """``(decided, owner)``: whether the ``provider: custom`` model block's own key picks the entry that
    owns ``base_url`` (it declares one there), and :func:`bare_custom_owner`'s answer (None: withheld)."""
    from agent.credential_pool import providers as cp
    if config is None:
        config = cp._load_config_safe() or {}
    url = cp._norm_url(base_url)
    return _model_block_credential(config, url) is not None, bare_custom_owner(url, config)


def bare_custom_withheld(base_url: Optional[str], config: Optional[dict] = None) -> bool:
    """Whether ``base_url`` has entries that :func:`bare_custom_owner` all ruled another account's:
    none lends the bare route its pool, so the model block must send its own key."""
    from agent.credential_pool import providers as cp
    if config is None:
        config = cp._load_config_safe() or {}
    url = cp._norm_url(base_url)
    shared = any(url and cp._norm_url(e.get("base_url")) == url for _, e in cp._iter_custom_providers(config))
    return shared and bare_custom_owner(url, config) is None


def _model_block_credential(config: dict, url: str) -> Optional[tuple[str, str]]:
    """``(api_key, key_env)`` a ``provider: custom`` model block on ``url`` declares, else None."""
    from agent.credential_pool import _norm_url
    model = config.get("model") if isinstance(config, dict) else None
    if not isinstance(model, dict) or str(model.get("provider") or "").strip().lower() != "custom":
        return None
    if not url or _norm_url(model.get("base_url")) != url:
        return None
    literal, env = _literal_key(model, ("api_key", "api")), _key_env_name(model)
    return (literal, env) if literal or env else None


def _literal_key(block: dict[str, Any], fields: tuple[str, ...] = ("api_key",)) -> str:
    """A block's inline key; an unexpanded ``${VAR}`` is none."""
    return next((v.strip() for v in (block.get(f) for f in fields)
                 if isinstance(v, str) and v.strip() and "${" not in v), "")


def _key_env_name(block: dict[str, Any]) -> str:
    return next((v.strip() for v in (block.get("key_env"), block.get("api_key_env")) if isinstance(v, str) and v.strip()), "")


def _entry_holds_credential(entry: dict[str, Any], literal: str, key_env: str) -> bool:
    """Whether ``entry``'s credential is the model block's, each taken the way the runtime takes it
    (inline key first, then ``key_env``): equal keys, or, when neither has an inline key, the same
    ``key_env`` (``hermes model`` writes ``model.api_key: ${VAR}`` beside ``key_env: VAR``). A
    ``key_cmd`` mints its own token, so it is another account's."""
    from agent.credential_pool import get_env_prefer_dotenv
    from hermes_cli.auth import has_usable_secret
    if str(entry.get("key_cmd") or "").strip():
        return False
    # The entry's raw ``api_key`` is what its ``config:<name>`` pool row carries, unresolved or not;
    # a placeholder beside ``key_env`` is never seeded (``_seed_custom_pool``), so it is no key.
    raw, entry_env = str(entry.get("api_key") or "").strip(), _key_env_name(entry)
    entry_literal = raw if has_usable_secret(raw) or not entry_env else ""
    if not literal and not entry_literal and key_env and entry_env == key_env:
        return True
    key = literal or (get_env_prefer_dotenv(key_env).strip() if key_env else "")
    own = entry_literal or (get_env_prefer_dotenv(entry_env).strip() if entry_env else "")
    return bool(key) and own == key


def bare_custom_owns_keyed_pool(base_url: Optional[str], pool_provider: str) -> bool:
    """Whether ``pool_provider`` (a durable ``providers.<key>`` slug) owns bare ``custom`` on ``base_url``."""
    from agent.credential_pool import _normalize_custom_pool_name
    owner = bare_custom_owner(base_url)
    return owner is not None and _normalize_custom_pool_name(str(owner[1].get("provider_key") or "")) == pool_provider


def pool_matches_runtime(
    pool: Any, provider: Optional[str], requested_provider: Optional[str], base_url: Optional[str],
    *, api_mode: Optional[str] = None, owner_entry: Optional[dict[str, Any]] = None,
) -> bool:
    """``credential_pool_matches_provider`` for a live runtime: a named entry's runtime carries
    ``provider: custom`` and its entry in ``requested_provider``, whose own pool is not the bare
    route's owner when entries share the URL."""
    from agent.credential_pool import credential_pool_matches_provider
    if isinstance(owner_entry, dict) and base_url:
        return credential_pool_matches_provider(
            pool, provider, base_url=base_url, api_mode=api_mode, owner_entry=owner_entry,
        )
    prov = str(provider or "").strip().lower()
    if prov == "custom" and (name := custom_runtime_name(provider, requested_provider, base_url)):
        return credential_pool_matches_provider(pool, name, base_url=base_url, api_mode=api_mode)
    requested = requested_provider.strip().lower() if isinstance(requested_provider, str) else ""
    return credential_pool_matches_provider(pool, provider, base_url=base_url, api_mode=api_mode) or bool(
        requested and requested != prov
        and credential_pool_matches_provider(pool, requested, base_url=base_url, api_mode=api_mode))


def snapshot_pool_matches(pool: Any, snapshot: Optional[dict[str, Any]]) -> bool:
    """:func:`pool_matches_runtime` for a ``_primary_runtime`` being restored: when the snapshot
    recorded the entry that owned it, only that entry's pool matches, so a live config edit can't
    make a fallback's same-URL pool pass for the primary's."""
    from agent.credential_pool import CUSTOM_POOL_PREFIX, _pool_keys_for_custom_entry, credential_pool_matches_provider
    snap = snapshot or {}
    if not pool_matches_snapshot_owner(pool, snap):
        return False
    owner, pool_key = snap.get(SNAPSHOT_OWNER_KEY), getattr(pool, "provider", None)
    api_mode = snap.get("api_mode")
    if isinstance(owner, dict) and owner.get("name") and isinstance(pool_key, str):
        identity = f"{CUSTOM_POOL_PREFIX}{str(owner.get('provider_key') or '').strip() or owner['name']}"
        return pool_key.strip().lower() in _pool_keys_for_custom_entry(owner["name"], owner) and (
            credential_pool_matches_provider(
                pool, identity, base_url=snap.get("base_url"), api_mode=api_mode, owner_entry=owner))
    return pool_matches_runtime(
        pool, snap.get("provider"), snap.get("requested_provider"), str(snap.get("base_url") or ""),
        api_mode=api_mode, owner_entry=owner if isinstance(owner, dict) else None)


def _raw_provider_pairs(config: Optional[dict] = None) -> list[tuple[str, dict[str, Any]]]:
    """``(normalized_name, entry)`` for every enabled ``providers:`` entry pre-deduplication."""
    from agent.credential_pool import providers as cp
    if config is None:
        config = cp._load_config_safe()
    if not isinstance(config, dict):
        return []
    try:
        from hermes_cli.config_providers import providers_dict_to_custom_providers
        raw = providers_dict_to_custom_providers(config.get("providers"))
    except (ImportError, TypeError, ValueError, AttributeError):
        return []
    return [
        (cp._normalize_custom_pool_name(entry["name"]), entry)
        for entry in raw
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    ]


def all_custom_provider_pairs(config: Optional[dict] = None) -> list[tuple[str, dict[str, Any]]]:
    """Pre-deduplication ``providers:`` entries followed by remaining compatible entries."""
    from agent.credential_pool import providers as cp
    raw_pairs = _raw_provider_pairs(config)
    seen_keys = {
        cp._normalize_custom_pool_name(str(e.get("provider_key") or ""))
        for _, e in raw_pairs
        if str(e.get("provider_key") or "").strip()
    }
    pairs = list(raw_pairs)
    for norm_name, entry in cp._iter_custom_providers(config):
        pk = cp._normalize_custom_pool_name(str(entry.get("provider_key") or ""))
        if pk and pk in seen_keys:
            continue
        pairs.append((norm_name, entry))
    return pairs


def keyed_custom_pool_matches(
    pool_provider: str, provider_norm: str, base_url: Optional[str], api_mode: Optional[str] = None,
) -> bool:
    """Match a durable ``providers.<key>`` pool against runtime identities (pre-dedup)."""
    from agent.credential_pool import providers as cp
    runtime_url = cp._norm_url(base_url)
    if not runtime_url:
        return False
    pairs = all_custom_provider_pairs()
    if provider_norm != "custom":
        aliases = cp._requested_custom_name_aliases(provider_norm)
        exact_pk = next(
            (cp._normalize_custom_pool_name(str(e.get("provider_key") or ""))
             for _, e in pairs
             if (pk := str(e.get("provider_key") or "").strip())
             and (aliases & cp._requested_custom_name_aliases(pk))),
            None,
        )
        if exact_pk and exact_pk != pool_provider:
            return False
    for normalized_name, entry in pairs:
        provider_key = cp._normalize_custom_pool_name(str(entry.get("provider_key") or ""))
        if provider_key != pool_provider:
            continue
        aliases = cp._custom_entry_name_aliases(normalized_name, entry)
        aliases |= {f"{cp.CUSTOM_POOL_PREFIX}{k}" for k in (normalized_name, provider_key) if k}
        configured_url = cp._norm_url(entry.get("base_url"))
        same = custom_pool_endpoint_matches(
            runtime_url, configured_url, entry=entry, provider_name=provider_key, api_mode=api_mode,
        )
        if provider_norm == "custom":
            if runtime_url == configured_url:
                return bare_custom_owns_keyed_pool(base_url, pool_provider)
            return same and not bare_custom_withheld(base_url)
        return bool(cp._requested_custom_name_aliases(provider_norm) & aliases) and same
    return False


def named_custom_entry(provider_name: Optional[str], config: Optional[dict] = None) -> Optional[tuple[str, dict[str, Any]]]:
    """``(normalized_name, entry)`` of the configured custom entry ``provider_name`` names, else None.
    Exact ``provider_key`` matches across raw ``providers:`` (pre-dedup) and compatible entries win
    over display-name aliases."""
    from agent.credential_pool import providers as cp
    aliases = cp._requested_custom_name_aliases(provider_name) if provider_name else set()
    if not aliases:
        return None
    pairs = all_custom_provider_pairs(config)
    exact = next(
        ((n, e) for n, e in pairs
         if (pk := str(e.get("provider_key") or "").strip())
         and (aliases & cp._requested_custom_name_aliases(pk))),
        None,
    )
    if exact is not None:
        return exact
    return next(((n, e) for n, e in pairs if aliases & cp._custom_entry_name_aliases(n, e)), None)


def custom_entry_for_identity(provider: Optional[str], config: Optional[dict] = None) -> Optional[tuple[str, dict[str, Any]]]:
    """``(normalized_name, entry)`` of the configured custom endpoint a provider identity names, the
    way the runtime resolves it: ``custom:<name>``, or a bare slug (Desktop's activate writes
    ``model.provider: <key>``; ``auxiliary.<task>.provider`` and fallbacks take one too). A canonical
    built-in name means its same-keyed entry only when the resolver routes it there (#151775).
    None for a built-in, bare ``custom`` and ``auto``: the one test of "is this a custom entry's
    identity" for every pool acquisition, never a name prefix."""
    from agent.credential_pool.providers import CUSTOM_POOL_PREFIX, _load_config_safe, _normalize_custom_pool_name
    name = str(provider or "").strip().lower()
    if not name or name in {"auto", "custom", "main"}:
        return None
    if config is None:
        config = _load_config_safe() or {}
    if name.startswith(CUSTOM_POOL_PREFIX):
        return named_custom_entry(name, config)
    from hermes_cli.runtime_provider_custom import named_custom_provider_config_path
    path = named_custom_provider_config_path(name, config)
    if path is None or path[0] != "providers":
        return None if path is None else named_custom_entry(name, config)
    key = _normalize_custom_pool_name(str(path[1]))
    return next(((n, e) for n, e in all_custom_provider_pairs(config)
                 if _normalize_custom_pool_name(str(e.get("provider_key") or "")) == key), None)


def pool_for_aux_provider(provider: Optional[str], pool_key: str, load: Callable[[str], Any],
                          base_url: Optional[str] = None) -> Any:
    """``load(pool_key)`` for an auxiliary pool read (the key peek, credential recovery). A custom
    entry's identity (``custom:<name>`` or its bare slug, also as the ``main`` provider's name) loads
    a slug that may also be a same-named built-in's pool, so it gets the entry-scoped view, bound to
    ``base_url``, the address actually called (default: the entry's); a built-in keeps its whole pool."""
    pool = load(pool_key)
    if pool is None:
        return pool
    match = custom_entry_for_identity(provider) or custom_entry_for_identity(pool_key)
    if match is None:
        return pool
    return entry_scoped_pool(pool, pool_key, match[1], str(base_url or "").strip() or None)


def _custom_identity(provider: Optional[str], requested_provider: Optional[str],
                     base_url: Optional[str]) -> tuple[bool, Optional[str]]:
    """``(is_custom, the entry's identity or None)`` for a runtime's provider / requested_provider
    pair: bare ``custom`` (matched by URL), ``custom:<name>``, or a bare slug
    ``custom_entry_for_identity`` resolves to a configured entry. A slug that is also a built-in's id
    names the entry only on the entry's address; elsewhere it is the built-in's own runtime."""
    from agent.credential_pool import CUSTOM_POOL_PREFIX
    identities = [str(v or "").strip().lower() for v in (provider, requested_provider)]

    def _names_entry(v: str) -> bool:
        if custom_entry_for_identity(v) is None:
            return False
        return builtin_pool_address(v) is None or custom_entry_for_endpoint(base_url, v) is not None

    # ``custom:<name>`` is custom even with no entry left: it then has no pool to borrow (fail closed).
    name = next((v for v in identities if v.startswith(CUSTOM_POOL_PREFIX)), None) or next(
        (v for v in identities if _names_entry(v)), None)
    return bool(name) or "custom" in identities, name


def is_custom_runtime(provider: Optional[str], requested_provider: Optional[str], base_url: Optional[str]) -> bool:
    """Whether a runtime's identity is a custom entry's (see ``_custom_identity``): its pool must come
    from ``load_runtime_pool``, never a raw ``load_pool`` of the slug a built-in may share."""
    return _custom_identity(provider, requested_provider, base_url)[0]


def custom_runtime_name(provider: Optional[str], requested_provider: Optional[str], base_url: Optional[str]) -> Optional[str]:
    """The configured entry identity a custom runtime is named for (see ``_custom_identity``); None for
    a built-in or a bare ``custom`` route, which only its URL identifies."""
    return _custom_identity(provider, requested_provider, base_url)[1]


def custom_header_name(provider: Optional[str], requested_provider: Optional[str], base_url: Optional[str],
                       api_key: Any = None) -> Optional[str]:
    """The ``provider_name`` a runtime's ``extra_headers`` lookup takes: its entry's identity, ``custom``
    for a bare ``custom`` route (its :func:`bare_custom_owner` picks them), None for a built-in. A bare
    route carrying *api_key* that a same-URL sibling (not the owner) holds sends that sibling's headers."""
    custom, name = _custom_identity(provider, requested_provider, base_url)
    if name or not custom:
        return name
    key = api_key.strip() if isinstance(api_key, str) else ""
    if not key:
        return "custom"
    from agent.credential_pool import providers as cp
    from hermes_cli.providers import custom_provider_slug
    config, url = cp._load_config_safe() or {}, cp._norm_url(base_url)
    owner = bare_custom_owner(url, config)
    if owner is not None and _entry_holds_credential(owner[1], key, ""):
        return "custom"
    holder = next((e for _n, e in cp._iter_custom_providers(config)
                   if url and cp._norm_url(e.get("base_url")) == url and _entry_holds_credential(e, key, "")), None)
    return "custom" if holder is None else custom_provider_slug(
        str(holder.get("name") or ""), str(holder.get("provider_key") or ""))


def runtime_header_name(runtime: Optional[dict], base_url: Optional[str], api_key: Any) -> Optional[str]:
    """:func:`custom_header_name` of *runtime* when a client forwards it (its own endpoint AND key),
    else None: an explicit endpoint or key of another account stays unbound."""
    from agent.credential_pool import _norm_url
    runtime = runtime if isinstance(runtime, dict) else {}
    if not base_url or _norm_url(runtime.get("base_url")) != _norm_url(base_url) or runtime.get("api_key") != api_key:
        return None
    return custom_header_name(runtime.get("provider"), runtime.get("requested_provider"), base_url, api_key)


def _resolve_custom_owner_match(
    base_url: Optional[str], name: Optional[str], *,
    api_mode: Optional[str] = None, owner_provider: Optional[str] = None,
) -> Optional[tuple[str, dict[str, Any]]]:
    """Resolve ``(normalized_name, entry)`` for a custom route, preferring an explicit durable
    ``owner_provider`` (active pool slug or pinned ``codex_model_provider``), then the codex id
    for ``codex_app_server`` routes, else ``custom_entry_for_endpoint(base_url, name, api_mode)``."""
    from agent.credential_pool import CUSTOM_POOL_PREFIX
    owner_id = str(owner_provider or "").strip().lower()
    if owner_id and not owner_id.startswith(CUSTOM_POOL_PREFIX):
        match = custom_entry_for_endpoint(base_url, owner_id, api_mode=api_mode)
        if match is not None:
            return match
    if api_mode == "codex_app_server" and name:
        from hermes_cli.runtime_provider import _named_custom_codex_id
        codex_id = _named_custom_codex_id(name, base_url=str(base_url or ""))
        if codex_id:
            match = custom_entry_for_endpoint(base_url, codex_id, api_mode=api_mode)
            if match is not None:
                return match
    return custom_entry_for_endpoint(base_url, name, api_mode=api_mode)


def pool_matches_snapshot_owner(candidate: Any, snapshot: Any) -> bool:
    """When *snapshot* recorded a custom owning entry (``SNAPSHOT_OWNER_KEY``), reject any
    scoped pool or credential entry belonging to another custom entry (e.g. a same-URL fallback
    neighbor like ``plain`` when primary owns ``opencode-go-a`` or ``first``)."""
    owner = snapshot.get(SNAPSHOT_OWNER_KEY) if isinstance(snapshot, dict) else None
    if not isinstance(owner, dict):
        return True
    raw_prov = getattr(candidate, "provider", None)
    if raw_prov is None:
        if not isinstance(candidate, str):
            return True
        raw_prov = candidate
    cand_prov = str(raw_prov or "").strip().lower()
    if not cand_prov:
        return False
    from agent.credential_pool import CUSTOM_POOL_PREFIX, _pool_keys_for_custom_entry
    allowed = [k.strip().lower() for k in _pool_keys_for_custom_entry(str(owner.get("name") or ""), owner) if k]
    if allowed and cand_prov not in allowed:
        return False
    if cand_prov.startswith(CUSTOM_POOL_PREFIX) and custom_pool_is_shared(cand_prov):
        target = str(snapshot.get("base_url") or owner.get("base_url") or "").strip()
        api_mode = snapshot.get("api_mode")
        entries_fn = getattr(candidate, "entries", None)
        rows = entries_fn() if callable(entries_fn) else ([candidate] if hasattr(candidate, "base_url") else [])
        if target and isinstance(rows, list) and any(
            not _row_serves(r, set(), target, cand_prov, entry=owner, shared=True, api_mode=api_mode)
            for r in rows
        ):
            return False
    return True


def runtime_entry_owner(
    provider: Optional[str], requested_provider: Optional[str], base_url: Optional[str],
    *, api_mode: Optional[str] = None, pool_provider: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Credential provenance of the entry that owns a custom runtime, for its ``_primary_runtime``
    snapshot: matched in the config the route runs on (the frozen scope, else the profile's), the way
    resolution matched it. Names only, never a secret. None for a built-in or an unowned endpoint."""
    custom, name = _custom_identity(provider, requested_provider, base_url)
    if not custom:
        return None
    match = _resolve_custom_owner_match(base_url, name, api_mode=api_mode, owner_provider=pool_provider)
    if match is None:
        return None
    norm_name, entry = match
    provenance = {k: entry.get(k) for k in ("provider_key", "base_url", "key_env", "api_key_env", "api_mode")}
    return {"name": norm_name, **provenance, "declares_credential": entry_declares_credential(entry)}


def load_runtime_pool(
    provider: Optional[str], base_url: Optional[str], requested_provider: Optional[str] = None,
    snapshot: Optional[dict[str, Any]] = None, *, api_mode: Optional[str] = None,
    owner_provider: Optional[str] = None,
) -> Any:
    """The pool for a runtime snapshot's identity. A custom runtime (``custom``, or a name that
    ``custom_entry_for_identity`` resolves) is the entry's, so it gets the entry-scoped view; a built-in identity loads its whole pool.
    Ownership and the pool key come from the runtime identity, never from the pool slug, which both
    share: a named identity keys on its own entry, not the first entry on its URL.

    ``snapshot`` is the ``_primary_runtime`` being restored: the owner it recorded wins over live
    config, so an edit can't reassign the endpoint or drop the entry's declared credential. A named
    identity whose snapshot recorded no owner gets None and keeps the snapshot's own credential."""
    from agent.credential_pool import _pool_keys_for_custom_entry, load_pool, resolve_runtime_pool_key
    effective_mode = api_mode or ((snapshot or {}).get("api_mode") if isinstance(snapshot, dict) else None)
    custom, name = _custom_identity(provider, requested_provider, base_url)
    if not custom:
        key = resolve_runtime_pool_key(provider, base_url)
        return load_pool(key) if key else None
    owner = (snapshot or {}).get(SNAPSHOT_OWNER_KEY)
    if snapshot is not None and name and not owner:
        return None
    effective_owner = owner_provider
    if not effective_owner and isinstance(snapshot, dict):
        pin = snapshot.get("codex_model_provider_pin")
        if isinstance(pin, tuple) and len(pin) == 2 and pin[0] == name:
            effective_owner = pin[1]
    match = (
        (owner["name"], owner)
        if owner
        else _resolve_custom_owner_match(base_url, name, api_mode=effective_mode, owner_provider=effective_owner)
    )
    if name and match is None:
        return None  # a named identity off its entry's address has no pool to borrow (fail closed)
    key = (_pool_keys_for_custom_entry(*match) or [""])[0] if match and (name or owner) else resolve_runtime_pool_key(provider, base_url)
    return entry_scoped_pool(load_pool(key), key, match[1] if match else None, base_url, api_mode=effective_mode) if key else None


def should_reload_switch_pool(
    agent: Any, old_norm: str, new_norm: str, old_provider: Any, new_provider: Any,
    old_req: str, old_base_url: str, explicit_base_url: str, old_mode: Any, api_mode: Any, old_pin: Any,
) -> bool:
    """Whether ``switch_model`` must reload ``agent._credential_pool`` (provider/endpoint moved,
    no pool attached, or a custom route changed ``api_mode`` or ``codex_model_provider`` pin)."""
    if old_norm != new_norm or getattr(agent, "_credential_pool", None) is None:
        return True
    from hermes_cli.route_identity import normalize_route_base_url
    is_new_custom = is_custom_runtime(new_provider, agent.requested_provider, agent.base_url)
    if explicit_base_url and normalize_route_base_url(explicit_base_url) != normalize_route_base_url(old_base_url):
        if ((old_provider or "").strip().lower() != (new_provider or "").strip().lower()
                or is_custom_runtime(old_provider, old_req, old_base_url) or is_new_custom):
            return True
    return is_new_custom and (api_mode != old_mode or getattr(agent, "_codex_model_provider_pin", None) != old_pin)


def load_route_pool(
    provider: Optional[str], base_url: Optional[str], requested_provider: Optional[str] = None,
    *, api_mode: Optional[str] = None, owner_provider: Optional[str] = None,
) -> Any:
    """The pool to attach when a live agent moves onto a route (fallback activation, ``/model``): a
    custom identity gets its entry's origin-bound view (``load_runtime_pool``), a built-in its own pool."""
    from agent.credential_pool import load_pool
    if _custom_identity(provider, requested_provider, base_url)[0]:
        return load_runtime_pool(
            provider, base_url, requested_provider, api_mode=api_mode, owner_provider=owner_provider,
        )
    return load_pool(str(provider or "").strip().lower())
