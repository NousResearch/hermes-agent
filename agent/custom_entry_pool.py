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


def entry_scoped_pool(pool: Any, pool_key: str, entry: Optional[dict[str, Any]], base_url: Optional[str] = None) -> Any:
    """The rows of ``pool`` the custom ``entry`` may send to ``base_url`` (default: the entry's own
    address). Every acquisition of a custom entry's pool goes through here.

    Ownership: a pool the entry shares with a same-named built-in yields only the entry's rows when
    the entry declares a credential. Origin binding: a row is kept only when it is one the entry
    re-seeds from its current config (``env:<its key_env>``, the ``config:`` row seeded from it or
    holding its key, ``model_config`` holding its key) or it recorded the same origin
    (scheme/host/port) as ``base_url``, so no key entered for one host, nor a built-in's seeded account,
    nor the key another entry declares under a shared name, follows the entry (#148352). A
    manual row that recorded no address is bound to the entry's current one first when the pool is
    the entry's alone (see ``bind_unrecorded_rows``); in a built-in's pool it keeps the built-in's
    own address (``recorded_address``); any other row without one is dropped.

    The pool itself when every row is kept, else a view sharing its rows and token baselines
    (persisting it merges into the stored pool under its lock), None when nothing is left.
    """
    from agent.credential_pool import CredentialPool
    if pool is None or not isinstance(entry, dict):
        return pool
    target = str(base_url or entry.get("base_url") or "").strip()
    bind_unrecorded_rows(pool, str(entry.get("base_url") or "").strip())
    rows = pool.entries()
    kept = _serving_rows(rows, str(pool_key or ""), entry, target)
    if len(kept) == len(rows):
        return pool
    if not kept:
        _warn_withheld_builtin_key(pool_key, entry, rows, target)
        return None
    view = CredentialPool(pool.provider, kept)
    view._persisted_token_pairs = pool._persisted_token_pairs
    return view


def _serving_rows(rows: list[Any], pool_key: str, entry: dict[str, Any], target: str) -> list[Any]:
    """The ``rows`` of the pool ``pool_key`` that ``entry`` may send to ``target`` (see ``entry_scoped_pool``)."""
    from agent.credential_pool import CUSTOM_POOL_PREFIX
    whole = pool_key.startswith(CUSTOM_POOL_PREFIX) or not entry_declares_credential(entry)
    own = _own_seeded_sources(entry)
    kept = [row for row in rows if (whole or row_owned_by_entry(row, entry)) and _row_serves(row, own, target, pool_key, entry)]
    if not entry_declares_credential(entry) and any(row.source == "model_config" for row in kept):
        # The ``model:`` block's key is for this very address: no same-named entry's key is borrowed beside it.
        kept = [row for row in kept if not str(row.source or "").startswith("config:")]
    return kept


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
        name, base_url_hostname(target) or "an unknown host", where,
        f" ({', '.join(env_vars)})" if env_vars else "", remedy)


def _own_seeded_sources(entry: dict[str, Any]) -> set[str]:
    """Env sources ``load_pool`` re-seeds from the entry's current config: they carry whatever key the
    entry holds now (an origin move strips it), never one recorded for an earlier address. Rows seeded
    from config.yaml itself (``config:<name>``, ``model_config``) are judged in ``_row_serves``."""
    return {f"env:{name}" for name in (str(entry.get(k) or "").strip() for k in ("key_env", "api_key_env")) if name}


def _entry_ident(entry: dict[str, Any]) -> Any:
    """What tells two entries apart: the config key, else (legacy list entries) name, address and model. As written:
    pool names spell a space as "-", so ``relay one`` and ``relay-one`` share a pool and are still two entries."""
    from agent.credential_pool import _norm_url
    key, name, model = (str(entry.get(k) or "").strip().lower() for k in ("provider_key", "name", "model"))
    return key or (name, _norm_url(entry.get("base_url")), model)


def _row_serves(row: Any, own_sources: set[str], target: str, pool_key: str, entry: dict[str, Any]) -> bool:
    from agent.credential_pool import _get_custom_provider_config, _norm_url
    from utils import same_base_url_origin
    source = str(getattr(row, "source", "") or "").strip()
    if source == "model_config" and _norm_url(getattr(row, "base_url", "")) != _norm_url(target):
        return False  # the ``model:`` block's key, for that block's address only
    if source == "model_config" or source.startswith("config:"):
        # Pools are shared by NAME, so the source does not say which entry declared the key. It serves the entry
        # it was seeded from and entries declaring that same key (one account listed once per model); an entry
        # naming another credential never takes it, and a key-less one only on the key's own origin (below).
        if _entry_holds_credential(entry, str(getattr(row, "access_token", None) or ""), "") or (
                source != "model_config" and _entry_ident(_get_custom_provider_config(pool_key) or {}) in (
                    _entry_ident(entry), *(entry.get("same_account_as") or ()))):
            return True
        if entry_declares_credential(entry):
            return False
    elif source in own_sources:
        return True
    url = recorded_address(row, pool_key)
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
    if not isinstance(pool, CredentialPool) or not base_url or builtin_pool_address(pool.provider) is not None:
        return []
    unbound = [row for row in pool.entries()
               if _is_manual_source(str(row.source or "")) and not str(row.base_url or "").strip()]
    for row in unbound:
        pool._replace_entry(row, replace(row, base_url=base_url.rstrip("/")))
    if unbound and _profile_owns_pool_provider(pool.provider):
        pool._persist()
    return unbound


def custom_entry_for_endpoint(
    base_url: Optional[str], provider_name: Optional[str] = None, config: Optional[dict] = None,
) -> Optional[tuple[str, dict[str, Any]]]:
    """``(normalized_name, entry)`` of the configured custom entry that owns ``base_url``: by name
    first (a named entry's pool never serves another URL), else by URL. ``config`` is a frozen
    route's config, whose entry owns the endpoint even after a live edit."""
    from agent.credential_pool import providers as cp
    if not base_url:
        return None
    url = cp._norm_url(base_url)
    if (named := named_custom_entry(provider_name, config)) is not None:
        entry_url = cp._norm_url(named[1].get("base_url"))
        return None if entry_url and entry_url != url else named
    return bare_custom_owner(url, config)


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


def pool_matches_runtime(pool: Any, provider: Optional[str], requested_provider: Optional[str],
                         base_url: Optional[str]) -> bool:
    """``credential_pool_matches_provider`` for a live runtime: a named entry's runtime carries
    ``provider: custom`` and its entry in ``requested_provider``, whose own pool is not the bare
    route's owner when entries share the URL."""
    from agent.credential_pool import credential_pool_matches_provider
    prov = str(provider or "").strip().lower()
    name = custom_runtime_name(provider, requested_provider, base_url)
    if prov == "custom" and name:
        return credential_pool_matches_provider(pool, name, base_url=base_url) or _holds_only_the_entrys_keys(pool, name, base_url)
    requested = requested_provider.strip().lower() if isinstance(requested_provider, str) else ""
    return credential_pool_matches_provider(pool, provider, base_url=base_url) or bool(
        requested and requested != prov
        and credential_pool_matches_provider(pool, requested, base_url=base_url)) or bool(
        name and _holds_only_the_entrys_keys(pool, name, base_url))  # ``/model`` and fallbacks run under the entry's name


def _holds_only_the_entrys_keys(pool: Any, name: str, base_url: Optional[str]) -> bool:
    """Whether ``pool`` (or one row selected from it) is of a pool of the entry ``name`` means on ``base_url`` and
    holds no other entry's row. The provider match reads the merged list view, which drops an entry that repeats
    another's display name and address, so it cannot tell for that one."""
    from agent.credential_pool import CredentialPool, PooledCredential, _pool_keys_for_custom_entry
    from agent.credential_pool.providers import _load_config_safe
    from hermes_cli.runtime_provider_custom import named_custom_provider_config_path
    if not isinstance(pool, (CredentialPool, PooledCredential)):
        return False
    if named_custom_provider_config_path(name, _load_config_safe() or {}) is None:
        return False  # a name with no entry left owns no pool, though its address may be another entry's
    match = custom_entry_for_endpoint(base_url, name)
    if match is None or pool.provider not in _pool_keys_for_custom_entry(*match):
        return False
    rows = pool.entries() if isinstance(pool, CredentialPool) else [pool]
    return len(_serving_rows(rows, pool.provider, match[1], str(base_url or "").strip())) == len(rows)


def snapshot_pool_matches(pool: Any, snapshot: Optional[dict[str, Any]]) -> bool:
    """:func:`pool_matches_runtime` for a ``_primary_runtime`` being restored: when the snapshot
    recorded the entry that owned it, only that entry's pool matches, so a live config edit can't
    make a fallback's same-URL pool pass for the primary's."""
    from agent.credential_pool import _pool_keys_for_custom_entry
    snap = snapshot or {}
    owner, pool_key = snap.get(SNAPSHOT_OWNER_KEY), getattr(pool, "provider", None)
    if isinstance(owner, dict) and owner.get("name") and isinstance(pool_key, str):
        # The recorded owner's pool, and only while that entry still serves the snapshot's address:
        # a moved entry's pool would swap the primary onto its new host.
        # Identified by its durable ``providers.<key>`` when it has one, so a display-name edit keeps it.
        from agent.credential_pool import CUSTOM_POOL_PREFIX, credential_pool_matches_provider
        identity = f"{CUSTOM_POOL_PREFIX}{str(owner.get('provider_key') or '').strip() or owner['name']}"
        keys, url = _pool_keys_for_custom_entry(owner["name"], owner), snap.get("base_url")
        if pool_key.strip().lower() not in keys:
            return False
        # A pool only the second check knows may be one a fallback onto a same-named entry left: it is the primary's
        # when the primary would load it now.
        return credential_pool_matches_provider(pool, identity, base_url=url) or (
            _holds_only_the_entrys_keys(pool, identity, url)
            and getattr(first_usable_view(keys, owner, url), "provider", None) == pool_key)
    if _entry_supplies_builtin_route_key(snap):
        return False
    return pool_matches_runtime(pool, snap.get("provider"), snap.get("requested_provider"), str(snap.get("base_url") or ""))


def _entry_supplies_builtin_route_key(snap: dict[str, Any]) -> bool:
    """Whether the snapshot's built-in route uses an endpoint whose ``providers:`` entry
    declares its own credential. Resolution then sends that key and attaches no pool: the
    built-in's rows are another account's, and one that recorded no address (a Claude Code login)
    would pass the endpoint check and take the entry's host."""
    from agent.credential_pool.providers import _load_config_safe, _norm_url
    from hermes_cli.runtime_provider_custom import owned_config_url_credential
    config = _load_config_safe() or {}
    model = config.get("model")
    model_cfg = model if isinstance(model, dict) else {}
    if snap.get("provider") == "openrouter":
        from hermes_cli.runtime_provider_backends import _openrouter_endpoint
        requested = str(snap.get("requested_provider") or "openrouter").strip().lower()
        url, _, native, context = _openrouter_endpoint(requested, model_cfg, None)
        if context and not native and url == _norm_url(snap.get("base_url")):
            owner = custom_entry_for_endpoint(url, config=config)
            return bool(owner and entry_declares_credential(owner[1]))
    declared, _ = owned_config_url_credential(str(snap.get("base_url") or ""), model_cfg,
                                              str(snap.get("provider") or ""), declaration_only=True)
    return declared


def named_custom_entry(provider_name: Optional[str], config: Optional[dict] = None) -> Optional[tuple[str, dict[str, Any]]]:
    """``(normalized_name, entry)`` of the configured custom entry ``provider_name`` names, else None.

    Resolution reads ``providers:`` first; the merged list view reads legacy entries first and drops the
    second of two entries with one name, address and model. On one address (or when the view has no match)
    resolution's entry is the answer, also when both hold one key: only it reaches the keys added to its own
    pool, which the session runs on. A key-less one names no account, so the list view's answer stands unless
    the ``model:`` block's key is its own (``bare_custom_key_owner``) or keys were added to its own pool."""
    from agent.credential_pool import providers as cp
    aliases = cp._requested_custom_name_aliases(provider_name) if provider_name else set()
    if not aliases:
        return None
    config = (cp._load_config_safe() if config is None else config) or {}
    named = next(((n, e) for n, e in cp._iter_custom_providers(config) if aliases & cp._custom_entry_name_aliases(n, e)), None)
    from hermes_cli.runtime_provider_custom import named_custom_provider_config_path
    chosen = _providers_entry_at(named_custom_provider_config_path(str(provider_name), config), config)
    if chosen is None or named == chosen or (named and cp._norm_url(named[1].get("base_url")) != cp._norm_url(chosen[1]["base_url"])):
        return named
    if entry_declares_credential(chosen[1]) or _own_pool_serves(chosen[1]) or (
            bare_custom_key_owner(chosen[1]["base_url"], config) == (True, chosen)):
        return chosen
    return named


def _own_pool_serves(entry: dict[str, Any]) -> bool:
    """Whether the pool under the entry's own config key stores a key for its address. Reads the store only."""
    from agent.credential_pool import _normalize_custom_pool_name
    from hermes_cli.auth import read_credential_pool
    from utils import same_base_url_origin
    key, url = _normalize_custom_pool_name(str(entry.get("provider_key") or "")), str(entry.get("base_url") or "")
    default = url if builtin_pool_address(key) is None else builtin_pool_address(key)  # as ``bind_unrecorded_rows``
    try:
        rows = read_credential_pool(key) if key else None
    except OSError:  # an unreadable store has no added key to offer; a key-less endpoint works without it
        return False
    return any(isinstance(row, dict) and same_base_url_origin(str(row.get("base_url") or default), url) for row in rows or ())


def _providers_entry_at(path: Optional[tuple], config: dict) -> Optional[tuple[str, dict[str, Any]]]:
    """``(normalized_name, entry)`` of the ``providers:`` entry at a config path resolution returned, else None."""
    from agent.credential_pool import _normalize_custom_pool_name
    from hermes_cli.config_providers import _normalize_custom_provider_entry
    if path is None or path[0] != "providers":
        return None
    try:
        entry = _normalize_custom_provider_entry(config["providers"][path[1]], provider_key=path[1])
    except TypeError:  # an option key that is not a string: the merged list view has no entry for it either
        return None
    return (_normalize_custom_pool_name(entry["name"]), entry) if entry else None


def custom_entry_for_identity(provider: Optional[str], config: Optional[dict] = None) -> Optional[tuple[str, dict[str, Any]]]:
    """``(normalized_name, entry)`` of the configured custom endpoint a provider identity names, the
    way the runtime resolves it: ``custom:<name>``, or a bare slug (Desktop's activate writes
    ``model.provider: <key>``; ``auxiliary.<task>.provider`` and fallbacks take one too). A canonical
    built-in name means its same-keyed entry only when the resolver routes it there (#151775).
    None for a built-in, bare ``custom`` and ``auto``: the one test of "is this a custom entry's
    identity" for every pool acquisition, never a name prefix."""
    from agent.credential_pool.providers import CUSTOM_POOL_PREFIX, _load_config_safe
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
    return _providers_entry_at(path, config)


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


def runtime_entry_owner(provider: Optional[str], requested_provider: Optional[str], base_url: Optional[str]) -> Optional[dict[str, Any]]:
    """Credential provenance of the entry that owns a custom runtime, for its ``_primary_runtime``
    snapshot: matched in the config the route runs on (the frozen scope, else the profile's), the way
    resolution matched it. Names only, never a secret. None for a built-in or an unowned endpoint."""
    custom, name = _custom_identity(provider, requested_provider, base_url)
    if not custom or (match := custom_entry_for_endpoint(base_url, name)) is None:
        return None
    norm_name, entry = match
    provenance = {k: entry.get(k) for k in ("provider_key", "base_url", "model", "key_env", "api_key_env")}
    # A pool of its own may be seeded from an entry that repeats its key; without the key, only that entry's identity says so.
    from agent.credential_pool import _get_custom_provider_config, _pool_keys_for_custom_entry
    seeders = [_get_custom_provider_config(key) or {} for key in _pool_keys_for_custom_entry(norm_name, entry)]
    twins = [_entry_ident(e) for e in seeders if (key := str(e.get("api_key") or "").strip()) and _entry_holds_credential(entry, key, "")]
    return {"name": norm_name, **provenance, "declares_credential": entry_declares_credential(entry), "same_account_as": twins}


def load_runtime_pool(
    provider: Optional[str], base_url: Optional[str], requested_provider: Optional[str] = None,
    snapshot: Optional[dict[str, Any]] = None,
) -> Any:
    """The pool for a runtime snapshot's identity. A custom runtime (``custom``, or a name that
    ``custom_entry_for_identity`` resolves) is the entry's, so it gets the entry-scoped view; a built-in identity loads its whole pool.
    Ownership and the pool key come from the runtime identity, never from the pool slug, which both
    share: a named identity keys on its own entry, not the first entry on its URL.

    ``snapshot`` is the ``_primary_runtime`` being restored: the owner it recorded wins over live
    config, so an edit can't reassign the endpoint or drop the entry's declared credential. A named
    identity whose snapshot recorded no owner gets None and keeps the snapshot's own credential."""
    from agent.credential_pool import _pool_keys_for_custom_entry, load_pool, resolve_runtime_pool_key
    custom, name = _custom_identity(provider, requested_provider, base_url)
    if not custom:
        key = resolve_runtime_pool_key(provider, base_url)
        return load_pool(key) if key else None
    owner = (snapshot or {}).get(SNAPSHOT_OWNER_KEY)
    if snapshot is not None and name and not owner:
        return None
    match = (owner["name"], owner) if owner else custom_entry_for_endpoint(base_url, name)
    if name and match is None:
        return None  # a named identity off its entry's address has no pool to borrow (fail closed)
    if match and (name or owner):
        return first_usable_view(_pool_keys_for_custom_entry(*match), match[1], base_url)
    key = resolve_runtime_pool_key(provider, base_url)
    return entry_scoped_pool(load_pool(key), key, match[1] if match else None, base_url) if key else None


def first_usable_view(keys: list[str], entry: dict[str, Any], base_url: Optional[str]) -> Any:
    """The entry's view of the first of its pools (``keys``, in the order resolution tries them) that holds a
    credential for it, so what a session leases later is what its requests use; its first pool's view when none does."""
    from agent.credential_pool import load_pool
    first = None
    for key in keys:
        view = entry_scoped_pool(load_pool(key), key, entry, base_url)
        if view is not None and view.has_credentials():
            return view
        first = view if key == keys[0] else first
    return first


def load_route_pool(provider: Optional[str], base_url: Optional[str], requested_provider: Optional[str] = None) -> Any:
    """The pool to attach when a live agent moves onto a route (fallback activation, ``/model``): a
    custom identity gets its entry's origin-bound view (``load_runtime_pool``), a built-in its own pool."""
    from agent.credential_pool import load_pool
    if _custom_identity(provider, requested_provider, base_url)[0]:
        return load_runtime_pool(provider, base_url, requested_provider)
    return load_pool(str(provider or "").strip().lower())
