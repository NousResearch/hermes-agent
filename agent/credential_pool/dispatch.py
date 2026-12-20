"""Tie main-loop recovery to the pool route a rejected request actually carried (#154360).

``tag_dispatched_route`` wraps the middleware continuation: when the SDK's final request carried the
agent's route key to the route's endpoint, the raised error records that route. Recovery of a
derived (``pool_derived``) key then renews or benches only that row, only while its generation is
current, and never falls back to ambient credentials; an unproven sender renews and benches nothing.
A 401 that keeps failing benches the row after two recoveries in one auth episode.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

from httpx import URL, Request

from agent.credential_pool.runtime import route_for_agent
from hermes_cli.route_identity import CredentialRoute

logger = logging.getLogger(__name__)
_TAG = "hermes_dispatched_route"


def sync_credential_pool_entry_id(agent: Any) -> None:
    """Rebind ``agent._credential_pool_entry_id`` from the current pool + key, and the key's derived
    route with it. OAuth refreshes can replace the token before recovery runs, so the key alone
    cannot attribute a failure; the stable entry ID can. Cleared when no pool is bound."""
    pool = getattr(agent, "_credential_pool", None)
    try:
        agent._credential_pool_entry_id = (
            pool.entry_id_for_api_key(getattr(agent, "api_key", None)) if pool is not None else None
        )
    except Exception:  # health: allow BLE001 -- a pool that cannot answer binds no row
        agent._credential_pool_entry_id = None
    if (route := route_for_agent(agent)) is not None:  # a derived key stays its row's, renewed or not
        agent._credential_pool_entry_id = route.credential_id
    agent._credential_route = route


def failed_identity(agent: Any, dispatch: Optional[CredentialRoute], api_key_hint: Any, credential_id: Any) -> tuple:
    """``(scoped, key, row id)`` a failure is attributed to: the dispatched route's row for an agent on
    a derived key, else the caller's identity."""
    scoped = scoped_route(agent) is not None
    if scoped and dispatch is not None:
        return scoped, dispatch.key, dispatch.credential_id
    return scoped, api_key_hint, credential_id


def reload_scoped_pool(agent: Any, load: Callable[[], Any]) -> None:
    """A restored snapshot whose key is derived needs its row's pool for the row's current route."""
    if getattr(agent, "_credential_pool", None) is None and scoped_route(agent) is not None:
        try:
            agent._credential_pool = load()
        except Exception as exc:  # health: allow BLE001 -- restore keeps the snapshot as before
            logger.debug("Restore could not reload the pool of a derived key (%s)", type(exc).__name__)
            agent._credential_pool = None


def scoped_route(agent: Any) -> Optional[CredentialRoute]:
    """The agent's derived pool route, when it holds one."""
    route = getattr(agent, "_credential_route", None)
    return route if isinstance(route, CredentialRoute) and route.provenance == "pool_derived" else None


def stale_profile(agent: Any) -> Any:
    """The provider profile whose stale-credential test and notice judge a derived key's failures (its
    renewal hook repairs the key), else None: other agents ask the ambient refresh owner."""
    if (route := scoped_route(agent)) is None:
        return None
    from providers import get_provider_profile
    return get_provider_profile(route.provider)


@contextmanager
def tag_dispatched_route(agent: Any) -> Iterator[None]:
    """Record on a failed request's error the pool route it was sent with (final headers, not defaults)."""
    route = getattr(agent, "_credential_route", None)
    try:
        yield
    except Exception as exc:  # health: allow BLE001 -- the transport error is re-raised unchanged
        if isinstance(route, CredentialRoute) and route.credential_id and _sent_on(route, _request_of(exc)):
            setattr(exc, _TAG, route)
        raise


def _request_of(error: Any) -> Optional[Request]:
    """The request ``error`` was raised for; httpx raises RuntimeError from ``.request`` when none was attached."""
    try:
        request = getattr(error, "request", None)
    except RuntimeError:
        return None
    return request if isinstance(request, Request) else None


def _sent_on(route: CredentialRoute, request: Optional[Request]) -> bool:
    if request is None or not route.base_url or request.method != "POST":
        return False
    base, url = URL(route.base_url), request.url
    if (url.scheme, url.host, url.port) != (base.scheme, base.host, base.port):
        return False
    if not url.path.startswith(base.path.rstrip("/") + "/"):
        return False
    auth, key = request.headers.get_list("Authorization"), request.headers.get_list("x-api-key")
    return (auth == [f"Bearer {route.key}"] and not key) or (key == [route.key] and not auth)


def dispatched_route(error: Any) -> Optional[CredentialRoute]:
    """The pool route a failed request carried, or None when it cannot be proven."""
    route = getattr(error, _TAG, None)
    return route if isinstance(route, CredentialRoute) else None


def recover_dispatched(agent: Any, dispatch: Optional[CredentialRoute], *, reason: str,
                       bench: Optional[Callable[[], bool]] = None) -> bool:
    """Renew the dispatched row's derived key and install it (True: retry). A stale dispatch installs
    the row's current route instead of renewing again; a row signed in again since the request is prepared
    from its new grant. ``bench`` (the 401 path) benches that row and rotates when the provider declines or
    that preparation fails, and once the row's auth episode (``credential_auth_recovery``) has counted
    ``_MAX_AUTH_REFRESH_ATTEMPTS`` recoveries; without it (``stale``) nothing is counted or benched."""
    from agent.credential_auth_recovery import _MAX_AUTH_REFRESH_ATTEMPTS, _episode
    from agent.credential_pool.runtime import _live, grant_fingerprint, held_route, renew_route

    pool = getattr(agent, "_credential_pool", None)
    if dispatch is None or pool is None or dispatch.provenance != "pool_derived":
        return False
    row = _live(pool, dispatch.credential_id)
    episode = None
    if bench is not None:  # a 401: every recovery counts in the row's auth episode, as an OAuth refresh does
        episode = _episode(agent, str(getattr(agent, "provider", "") or ""), dispatch.credential_id)
        grant = grant_fingerprint(row) if row is not None else None
        if grant is not None and episode.get("grant") not in (None, grant):
            episode["refreshes"] = 0
        if grant is not None:
            episode["grant"] = grant
        if episode["refreshes"] >= _MAX_AUTH_REFRESH_ATTEMPTS:
            logger.warning("Pool auth failure persists after %s recoveries for pool entry %s; benching it",
                           _MAX_AUTH_REFRESH_ATTEMPTS, dispatch.credential_id)
            return bench()
    current = renew_route(pool, dispatch, reason=reason)
    row = _live(pool, dispatch.credential_id)
    regranted = current is None and row is not None and held_route(row) is None
    if (current is not None or regranted) and row is not None and agent._swap_credential(row) is not False:
        if episode is not None:  # a renewal, a route another session installed, or the new grant's
            grant = grant_fingerprint(row)
            if episode.get("grant") not in (None, grant):
                episode["refreshes"] = 0
            episode["grant"] = grant
            episode["refreshes"] += 1
        return True
    if current is not None:
        return False
    return bench() if bench is not None else False


def renew_stale(agent: Any, error: Any) -> bool:
    """The stale-credential repair of a derived pool key: its dispatched row only, never benched."""
    return scoped_route(agent) is not None and recover_dispatched(agent, dispatched_route(error), reason="stale")
