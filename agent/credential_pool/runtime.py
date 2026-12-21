"""Runtime-only pool credentials (#154360): the key and endpoint a provider derives for one row.

The one producer of a pool row's derived ``CredentialRoute``. A provider's ``prepare_pool_entry``
runs on a copy of the selected row with its durable grant, outside the pool lock: a typed
``PoolRuntimeCredential`` becomes a ``pool_derived`` route, a differing string a ``pool`` route.
The route is held in memory for this process (keyed by home, provider and row) only while the
row still carries the grant it was derived from. A route another session installed meanwhile wins:
from the same grant, or from the row's new grant when it was signed in again while the hook ran
(without one, the result for the old grant is dropped). ``renew_route`` re-mints the route a failed
request carried. Nothing here is ever written to the auth store.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import logging
import secrets
import threading
from dataclasses import replace
from typing import Any, NamedTuple, Optional

from hermes_cli.auth_constants import AuthError
from hermes_cli.route_identity import CredentialRoute

logger = logging.getLogger(__name__)
_LOCK = threading.RLock()
_HELD: dict[tuple[str, str, str], tuple[str, CredentialRoute]] = {}


class PoolRouteRefused(AuthError):
    """A provider's derived credential may not be installed or sent on this route."""

    def __init__(self, provider: str) -> None:
        super().__init__("The pool runtime credential is not admitted for this route",
                         provider=provider, code="pool_runtime_credential_refused")


def _slot(entry: Any) -> tuple[str, str, str]:
    from hermes_constants import hermes_home_key
    return hermes_home_key(), str(getattr(entry, "provider", "") or ""), str(getattr(entry, "id", "") or "")


def grant_fingerprint(entry: Any) -> str:
    """The row's durable credential generation: its grant and endpoint (a digest; never logged)."""
    parts = (getattr(entry, "access_token", None), getattr(entry, "refresh_token", None), getattr(entry, "base_url", None))
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def held_route(entry: Any) -> Optional[CredentialRoute]:
    """The derived route held for ``entry`` while the row carries the grant it was derived from."""
    held = _HELD.get(_slot(entry)) if _HELD else None
    return held[1] if held is not None and held[0] == grant_fingerprint(entry) else None


def retire_routes(provider: str, row_ids: Any) -> None:
    """Forget the derived routes of removed rows, so a recreated row never inherits one."""
    with _LOCK:
        for row_id in row_ids or ():
            _HELD.pop(_slot(_Row(provider, row_id)), None)


class _Row:
    def __init__(self, provider: str, row_id: str) -> None:
        self.provider, self.id = provider, row_id


def _origins(profile: Any) -> frozenset:
    declared = tuple(getattr(profile, "credential_pool_base_urls", ()) or ())
    return frozenset(url for url in (*declared, getattr(profile, "base_url", "") or "") if url)


def has_preparation_hook(profile: Any) -> bool:
    """Whether ``profile`` derives a row's request key (``prepare_pool_entry``) instead of sending it as stored."""
    from agent.provider_route_hooks import overrides_hook
    return overrides_hook(profile, "prepare_pool_entry")


def _live(pool: Any, row_id: Any, fallback: Any = None) -> Any:
    """The current row ``row_id``: from ``pool``, reconciled with the auth store when ``pool`` is
    store-backed so another pool instance's re-grant or removal is seen without clobbering ``_HELD``.
    Reference-only rows (empty tokens on disk) keep their hydrated in-memory row."""
    rows = pool.entries() if pool is not None else [fallback]
    row = next((e for e in rows if e is not None and getattr(e, "id", None) == row_id), None)
    seen = getattr(pool, "_store_seen", None)
    provider = getattr(pool, "provider", None)
    if row is None or seen is None or not provider or not row_id:
        return row
    try:
        from agent.credential_pool.entries import PooledCredential
        from agent.credential_pool_selection import persisted_row
        from hermes_cli.auth import read_credential_pool
        persisted = persisted_row(read_credential_pool(provider), str(row_id))
    except Exception:  # health: allow BLE001 -- unreadable store falls back to in-memory row
        return row
    if not persisted:
        return None if str(row_id) in seen else row
    if not (str(persisted.get("access_token") or "").strip() or str(persisted.get("refresh_token") or "").strip()):
        return row  # reference-only env/borrowed row: secrets are stripped on disk, keep hydrated row
    pairs = getattr(pool, "_persisted_token_pairs", None)
    disk_pair = (persisted.get("access_token"), persisted.get("refresh_token"))
    if isinstance(pairs, dict) and pairs.get(str(row_id)) == disk_pair != (row.access_token, row.refresh_token):
        return row  # disk still holds the old pair we last saw persisted while memory moved on
    stored = PooledCredential.from_dict(provider, persisted)
    if grant_fingerprint(stored) == grant_fingerprint(row):
        return row
    with getattr(pool, "_lock", None) or _LOCK:
        if isinstance(pairs, dict):
            pairs[str(row_id)] = disk_pair
        if callable(replace_entry := getattr(pool, "_replace_entry", None)):
            replace_entry(row, stored)
    return stored


def _install(pool: Any, row_id: str, stamp: str, route: Optional[CredentialRoute], fallback: Any = None,
             current: Optional[CredentialRoute] = None) -> Optional[CredentialRoute]:
    """The route the row holds once ``route`` (None: nothing new) is offered: the route another session
    installed from the same grant since ``current`` was read, else ``route``. When the grant changed since
    ``stamp`` was taken (the row was signed in again), the route held for its new grant, if any. None when
    the row is gone."""
    with (getattr(pool, "_lock", None) or _LOCK), _LOCK:
        live = _live(pool, row_id, fallback)
        if live is None:
            return None
        held = held_route(live)
        if grant_fingerprint(live) != stamp:
            return held
        if held is not None and held != current:
            return held
        if route is not None:
            _HELD[_slot(live)] = (stamp, route)
        return route


def route_row(pool: Any, entry: Any, route: CredentialRoute) -> Any:
    """The row ``route`` is held for: ``entry``, or the row as it now reads when it was signed in again while
    its hook ran and ``route`` is its new grant's (so no key is read off the old grant's row)."""
    if not route.generation or held_route(entry) == route:
        return entry
    live = _live(pool, getattr(entry, "id", None), entry)
    return live if live is not None and held_route(live) == route else entry


def _durable(entry: Any, name: str, stored: str) -> str:
    """The row's own ``runtime_<name>`` before any derived route (test doubles: their attributes)."""
    from agent.credential_pool.entries import PooledCredential
    if isinstance(entry, PooledCredential):
        return str(getattr(entry, f"durable_runtime_{name}")() or "")
    return str(getattr(entry, f"runtime_{name}", None) or getattr(entry, stored, None) or "")


def plain_route(entry: Any, provider: str, owner: str) -> CredentialRoute:
    """The route of a row whose stored key is what a request sends."""
    return CredentialRoute(provider, owner, base_url=_durable(entry, "base_url", "base_url"),
                           key=_durable(entry, "api_key", "access_token"), provenance="pool",
                           credential_id=getattr(entry, "id", None))


def prepare_route(entry: Any, *, provider: str, pool: Any = None, profile: Any = None) -> Optional[CredentialRoute]:
    """The route ``entry`` is sent on: its held typed route, else the provider's preparation of a copy
    of the row with its durable grant; a route another session installed meanwhile wins (``_install``).
    None when a string hook yields no usable key, or the grant changed while it ran and no route is held for
    the new one; ``PoolRouteRefused`` when a typed result names an undeclared endpoint, the grant changed
    while the hook ran and no pool_derived route with the same origins is held for the new one, or a
    provider that declares its endpoints (``credential_pool_base_urls``) fails or returns no key."""
    from hermes_cli.auth import has_usable_secret
    from providers.base import PoolRuntimeCredential

    owner = str(getattr(pool, "provider", "") or getattr(entry, "provider", "") or provider)
    plain = plain_route(entry, provider, owner)
    if not has_preparation_hook(profile):
        return plain if has_usable_secret(plain.key) else None
    origins = _origins(profile)
    held = held_route(entry)
    if held is not None and held.provenance == "pool_derived" and held.origins == origins:
        return held  # installed once; renewal replaces it
    typed_policy = bool(getattr(profile, "credential_pool_base_urls", ()))
    stamp, snapshot = grant_fingerprint(entry), copy.deepcopy(entry)
    try:
        result = profile.prepare_pool_entry(snapshot, plain.key)
    except Exception as exc:  # health: allow BLE001 -- plugin hook boundary; its text may carry secrets
        if typed_policy:
            logger.debug("Pool preparation hook for %s failed (%s)", provider, type(exc).__name__)
            raise PoolRouteRefused(provider) from None
        raise
    if isinstance(result, PoolRuntimeCredential):
        default = plain.base_url or str(getattr(profile, "base_url", "") or "")
        endpoint = default if result.base_url is None else result.base_url
        route = CredentialRoute(provider, owner, base_url=endpoint, key=result.api_key, provenance="pool_derived",
                                origins=origins, credential_id=entry.id, generation=secrets.token_hex(8))
        named_ok = result.base_url is None or result.base_url in origins  # exact: a plugin URL is never normalised
        if not (has_usable_secret(result.api_key) and named_ok and route.admits(endpoint)):
            raise PoolRouteRefused(provider)
        installed = _install(pool, entry.id, stamp, route, entry, held)
        if installed is None or installed.provenance != "pool_derived" or installed.origins != origins:
            raise PoolRouteRefused(provider)
        return installed
    if not (isinstance(result, str) and has_usable_secret(result)):
        if typed_policy:  # declared endpoints, no key: nothing is sent, and no stored grant goes in its place
            raise PoolRouteRefused(provider)
        return None  # a string hook that returns no key: the generic API-key lookup answers, as before
    endpoint = _durable(snapshot, "base_url", "base_url")
    if (result, endpoint) == (plain.key, plain.base_url):
        return plain
    if held is not None and (held.key, held.base_url) == (result, endpoint):
        return _install(pool, entry.id, stamp, held, entry, held)
    route = replace(plain, base_url=endpoint, key=result, generation=secrets.token_hex(8))
    return _install(pool, entry.id, stamp, route, entry, held)


def renew_route(pool: Any, dispatched: CredentialRoute, *, reason: str) -> Optional[CredentialRoute]:
    """The dispatched row's route renewed by its provider (``refresh_pool_runtime_credentials``), or the
    row's current route once it moved past ``dispatched``, before or while the hook ran. None when the
    row is gone, signed in again with no route held for its new grant, or the provider declines or names
    an endpoint outside its origins."""
    from hermes_cli.auth import has_usable_secret
    from providers import get_provider_profile
    from providers.base import PoolRuntimeCredential

    with (getattr(pool, "_lock", None) or _LOCK), _LOCK:
        live = _live(pool, dispatched.credential_id)
        held = held_route(live) if live is not None else None
        if live is None or held is None or held.provenance != "pool_derived":
            return None
        if held.generation != dispatched.generation:
            return held
        stamp, snapshot = grant_fingerprint(live), copy.deepcopy(live)
    profile = get_provider_profile(dispatched.provider)
    try:
        result = profile.refresh_pool_runtime_credentials(snapshot, reason=reason) if profile is not None else None
    except Exception as exc:  # health: allow BLE001 -- plugin hook boundary; its text may carry secrets
        logger.debug("Pool renewal hook for %s failed (%s)", dispatched.provider, type(exc).__name__)
        result = None
    renewed = None
    if isinstance(result, PoolRuntimeCredential) and has_usable_secret(result.api_key):
        renewed = replace(held, key=result.api_key, base_url=result.base_url or held.base_url, generation=secrets.token_hex(8))
        if (result.base_url is not None and result.base_url not in held.origins) or not renewed.admits(renewed.base_url):
            renewed = None  # an endpoint outside the provider's origins is never installed
    return _install(pool, live.id, stamp, renewed, live, held)


class PoolSend(NamedTuple):
    """A hooked provider's pool row as one core send takes it: the producer's key and where it goes."""

    key: str
    base_url: str
    picked: Any  # the ``hermes_cli.runtime_provider.PoolKey`` (pool, row, key, route)


def hooked(provider: str) -> bool:
    """Whether ``provider``'s profile derives its pool rows' request keys (``prepare_pool_entry``)."""
    from providers import get_provider_profile
    return has_preparation_hook(get_provider_profile(provider))


def derived_url(route: CredentialRoute, provider: str, url: Optional[str] = None, model_cfg: Optional[dict] = None) -> str:
    """Where a pool_derived ``route``'s key goes: ``url`` where the route admits it, else its own endpoint;
    never past or around a ``model.base_url`` relay outside its origins (``PoolRouteRefused``)."""
    from hermes_cli.runtime_provider import _config_base_url_for_provider, _get_model_config
    relay = _config_base_url_for_provider(_get_model_config() if model_cfg is None else model_cfg, provider)
    if (relay and not route.declares(relay)) or (url and not route.admits(url)):
        raise PoolRouteRefused(provider)
    return url or route.base_url


def pool_send(provider: str, pool: Any, *, url: Optional[str] = None, model: Optional[str] = None,
              mode: str = "select", prefer: Optional[str] = None, endpoint_url: Optional[str] = None,
              as_called: Any = None, own_fallback: bool = False) -> Optional[PoolSend]:
    """The one rule for a core send of a hooked provider's pool row: its key comes only from the producer
    (``choose_pool_key(fail_closed=True)``), among the rows serving ``endpoint_url`` as ``as_called`` reaches
    it (#68237). A pool_derived key goes where ``derived_url`` admits it; a string hook's key to ``url``, else
    where the hook left the row, as the main runtime sends it. None when no row is in rotation, or when none
    serves ``endpoint_url`` or the one serving it yields no key for a caller with its ``own_fallback`` (a
    separate account's order, #160726). ``PoolRouteRefused`` when nothing may be sent (a refusal, a hook error,
    an unadmitted URL; for any other caller, rows in rotation none of which yields a key for ``endpoint_url``):
    the caller builds no client and takes neither the stored grant nor another credential."""
    from hermes_cli.runtime_provider import choose_pool_key
    try:
        picked = choose_pool_key(pool, provider, model=model, endpoint_url=endpoint_url, as_called=as_called,
                                 mode=mode, prefer=prefer, fail_closed=True)
    except PoolRouteRefused:
        raise
    except Exception as exc:  # health: allow BLE001 -- plugin hook boundary; its text may carry secrets
        logger.debug("Pool send for %s refused after %s", provider, type(exc).__name__)
        raise PoolRouteRefused(provider) from None
    if picked is None:
        if endpoint_url and not own_fallback and pool is not None and pool.has_available(model=model):
            raise PoolRouteRefused(provider)
        return None
    route = picked.route
    if route is not None and route.provenance == "pool_derived":
        return PoolSend(picked.api_key, derived_url(route, provider, url), picked)
    return PoolSend(picked.api_key, url or getattr(route, "base_url", "") or "", picked)


def prepare_quietly(agent: Any, pool: Any, entry: Any) -> None:
    """Install ``entry``'s derived route before asking where it serves; a refusal leaves it as stored."""
    from providers import get_provider_profile
    provider = str(getattr(agent, "provider", "") or "")
    with contextlib.suppress(PoolRouteRefused):
        prepare_route(entry, provider=provider, pool=pool, profile=get_provider_profile(provider))


def route_for_agent(agent: Any) -> Optional[CredentialRoute]:
    """The derived route serving ``agent``'s key: its own while it still sends that key, even once its row
    was renewed or signed in again (recovery installs the row's current route), else its bound row's.
    None for a plain or string-hooked row, another key, or no pool."""
    pool, key = getattr(agent, "_credential_pool", None), getattr(agent, "api_key", None)
    if pool is None or not key:
        return None
    mine = getattr(agent, "_credential_route", None)
    if isinstance(mine, CredentialRoute) and mine.provenance == "pool_derived" and mine.key == key:
        return mine
    if not _HELD:
        return None
    try:
        row_id = getattr(agent, "_credential_pool_entry_id", None) or pool.entry_id_for_api_key(key)
        if not row_id or _slot(_Row(getattr(pool, "provider", ""), str(row_id))) not in _HELD:
            return None
        row = _live(pool, row_id)
    except Exception:  # health: allow BLE001 -- a pool that cannot answer binds no route
        return None
    current = held_route(row) if row is not None else None
    return current if current is not None and current.provenance == "pool_derived" and current.key == key else None
