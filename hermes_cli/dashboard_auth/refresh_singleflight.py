"""Single-flight + short replay cache for rotating refresh tokens (both refresh paths).

Rotating refresh tokens with reuse detection (Nous Portal, Authelia, most OIDC IdPs) make a
replay of an already-rotated RT fatal: the provider revokes the whole session. The desktop and
the browser both fire bursts of parallel requests on wake or after the access token lapses,
each still carrying the same old RT, so the gateway must let exactly ONE of them reach the
provider and hand the rotated session to the rest. The cookie gate (``middleware``) and the
native bearer route (``routes.auth_native_refresh``) share this one flight table.

A provider hint only orders discovery: it must neither split one rotating credential's lock
nor let an unrelated provider reuse its result. Raw refresh tokens are never keys.
"""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from hermes_cli.dashboard_auth.base import DashboardAuthProvider, RefreshExpiredError, Session
from hermes_cli.dashboard_auth.request_utils import keyed_identity, scan_session_providers

# The success TTL covers the window between the winning response and the siblings' arrival
# (a laptop waking from sleep can deliver its burst over many seconds); the failure TTL only
# absorbs a retry storm against a token the provider has already declared dead.
_SUCCESS_TTL = 30.0
_FAILURE_TTL = 5.0
_MAX_ENTRIES = 256
# How long rotated-away ancestor tokens stay linked to their rotation chain. Staggered client
# retry loops can resurface with an older RT minutes after newer tokens were already issued.
_CHAIN_LINK_TTL = 300.0
_MAX_CHAIN_LINKS = 1024
_guard = threading.Lock()


@dataclass
class _Flight:
    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0
    # Bumped by ``forget`` for this login: a refresh that started before its logout must not cache.
    generation: int = 0


@dataclass
class _Chain:
    """One rotating token family: all member tokens serialize under one lock and share its tip."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    generation: int = 0
    latest: tuple[float, DashboardAuthProvider, Session] | None = None


# Hold the provider itself while caching: replacement (including same-name scoped
# registrations) invalidates identity, and Python cannot recycle its id under a live entry.
_cache: dict[tuple[int, bytes], tuple[float, DashboardAuthProvider, Session | None]] = {}
_flights: dict[tuple[int, bytes], _Flight] = {}
# Maps (provider identity, token digest) -> (expiry, chain). Values hold the _Chain directly so
# a caller that resolved a chain keeps it alive even if a mapping entry is later pruned.
_token_to_chain: dict[tuple[int, bytes], tuple[float, _Chain]] = {}


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def _prune_chain_links(now: float) -> None:
    # Caller holds _guard.
    for key, (expires, _chain) in list(_token_to_chain.items()):
        if expires <= now:
            del _token_to_chain[key]
    while len(_token_to_chain) > _MAX_CHAIN_LINKS:
        del _token_to_chain[min(_token_to_chain, key=lambda key: _token_to_chain[key][0])]


def _link_chain_token(key: tuple[int, bytes], chain: _Chain, now: float) -> None:
    # Caller holds _guard. Re-insert so expiry order tracks the most recently refreshed tip.
    _token_to_chain.pop(key, None)
    _token_to_chain[key] = (now + _CHAIN_LINK_TTL, chain)


def forget(refresh_token: str) -> None:
    """Drop every replayable result of the login *refresh_token* belongs to (logout). Without it
    a copy of an RT rotated within the success TTL keeps getting the cached session after the
    provider revoked it. Follows the rotation chain both ways: each cached entry links the RT it
    was keyed on to the RT it handed out."""
    linked = {_digest(refresh_token)}
    with _guard:
        _prune_chain_links(time.monotonic())
        victim_chains: list[_Chain] = []
        for key, (_expires, chain) in list(_token_to_chain.items()):
            latest_d = _digest(chain.latest[2].refresh_token) if chain.latest and chain.latest[2].refresh_token else None
            if key[1] in linked or (latest_d is not None and latest_d in linked):
                if all(existing is not chain for existing in victim_chains):
                    victim_chains.append(chain)
        for chain in victim_chains:
            chain.generation += 1
            chain.latest = None
            for key in [k for k, (_e, v) in _token_to_chain.items() if v is chain]:
                del _token_to_chain[key]
                linked.add(key[1])
        changed = True
        while changed:
            changed = False
            for key, (_, _, session) in list(_cache.items()):
                issued = _digest(session.refresh_token) if session and session.refresh_token else None
                if key[1] in linked or issued in linked:
                    del _cache[key]
                    linked.update(d for d in (key[1], issued) if d)
                    changed = True
        # Only this login's flights: another login's burst must keep sharing its one rotation.
        for key, flight in _flights.items():
            if key[1] in linked:
                flight.generation += 1


def _prune(now: float) -> None:
    for key, (expires, _, _) in list(_cache.items()):
        if expires <= now:
            del _cache[key]
    while len(_cache) > _MAX_ENTRIES:
        del _cache[min(_cache, key=lambda key: _cache[key][0])]
    _prune_chain_links(now)


def _lookup_chain(provider: DashboardAuthProvider, token: str) -> _Chain | None:
    key = (id(provider), _digest(token))
    with _guard:
        _prune_chain_links(time.monotonic())
        entry = _token_to_chain.get(key)
        if entry is None or entry[0] <= time.monotonic():
            return None
        chain = entry[1]
        if chain.latest is not None and chain.latest[1] is not provider:
            return None
        return chain


def _record_chain_rotation(
        provider: DashboardAuthProvider, token: str, session: Session, now: float,
        chain: _Chain | None = None) -> None:
    # Caller holds _guard. A chain-aware refresh must keep its resolved chain even if its links
    # expired or were pruned while provider I/O was in flight: waiters still hold that chain.
    if not session.refresh_token or not provider.refresh_reuse_detection:
        return
    input_key = (id(provider), _digest(token))
    if chain is None:
        existing = _token_to_chain.get(input_key)
        chain = existing[1] if existing is not None else _Chain()
    if chain.latest is None or now >= chain.latest[0]:
        chain.latest = (now, provider, session)
    _link_chain_token(input_key, chain, now)
    _link_chain_token((id(provider), _digest(session.refresh_token)), chain, now)
    _prune_chain_links(now)


def _refresh_in_chain(provider: DashboardAuthProvider, token: str, chain: _Chain) -> Session | None:
    """Refresh within one rotation chain so ancestor retries never replay a consumed RT."""
    key = (id(provider), _digest(token))
    with chain.lock:
        with _guard:
            cached = _cache.get(key)
            if cached is not None and cached[0] > time.monotonic() and cached[1] is provider:
                return cached[2]
            generation = chain.generation
            latest = chain.latest
        now = time.monotonic()
        if (provider.refresh_reuse_detection and latest is not None and latest[1] is provider
                and now - latest[0] < _SUCCESS_TTL):
            session = latest[2]
            with _guard:
                if generation == chain.generation:
                    _cache[key] = (latest[0] + _SUCCESS_TTL, provider, session)
                    # The caller's chain link keeps its own original expiry: serving a grace hit
                    # must not turn a rotated-away ancestor's link into a sliding permanent window.
                    _prune(now)
            return session
        call_token = token
        if latest is not None and latest[1] is provider and latest[2].refresh_token:
            call_token = latest[2].refresh_token
        try:
            session = provider.refresh_session(refresh_token=call_token)
        except RefreshExpiredError:
            session = None
        # ProviderError and unexpected execution failures are deliberately not cached.
        with _guard:
            now = time.monotonic()
            if generation == chain.generation:
                if session is None or provider.refresh_reuse_detection:
                    _cache[key] = (now + (_SUCCESS_TTL if session is not None else _FAILURE_TTL), provider, session)
                if session is not None:
                    # Re-link the token actually consumed at the provider (the chain tip when an
                    # ancestor rotated it), not just the caller's presentation. Otherwise the
                    # consumed tip's link keeps its issuance-clock expiry and a delayed retry with
                    # it misses the chain and replays the consumed RT into reuse detection.
                    _record_chain_rotation(provider, call_token, session, now, chain=chain)
            _prune(now)
        return session


def _refresh_provider(provider: DashboardAuthProvider, token: str) -> Session | None:
    if getattr(provider, "refresh_reuse_detection", False):
        chain = _lookup_chain(provider, token)
        if chain is not None:
            return _refresh_in_chain(provider, token, chain)
    # Keyed on the token alone: whoever presents this RT already owns the session, and a client
    # that changed network between two requests of one burst must still hit the cache.
    key = (id(provider), _digest(token))
    with _guard:
        _prune(time.monotonic())
        flight = _flights.setdefault(key, _Flight())
        flight.users += 1
    try:
        with flight.lock:
            with _guard:
                cached = _cache.get(key)
                if cached is not None and cached[0] > time.monotonic() and cached[1] is provider:
                    return cached[2]
                generation = flight.generation
            try:
                session = provider.refresh_session(refresh_token=token)
            except RefreshExpiredError:
                session = None
            # ProviderError and unexpected execution failures are deliberately not cached.
            with _guard:
                now = time.monotonic()
                if generation == flight.generation:
                    if session is None or provider.refresh_reuse_detection:
                        _cache[key] = (now + (_SUCCESS_TTL if session is not None else _FAILURE_TTL), provider, session)
                    if session is not None:
                        _record_chain_rotation(provider, token, session, now)
                _prune(now)
            return session
    finally:
        with _guard:
            flight.users -= 1
            if flight.users == 0:
                _flights.pop(key, None)


def refresh_session_coalesced(
    token: str, provider_hint: str, *, phase: str, log: logging.Logger,
    on_rejected: Optional[Callable[[str], None]] = None,
    on_unreachable: Optional[Callable[[str], None]] = None,
) -> Optional[tuple[Session, str]]:
    """Rotate ``token`` through the provider stack with per-provider single-flight.

    ``(Session, provider_name)`` or ``None`` when every provider rejects the token; the name, the
    session's ``provider`` and the callbacks' argument are the provider's registry key. A
    ``ProviderError`` propagates when nothing rotated and one provider was unreachable
    (``scan_session_providers`` semantics, so callers keep their 503-not-relogin handling).
    Synchronous and network-bound: async callers run it in a threadpool.
    """
    def _call(entry):
        session = _refresh_provider(entry.provider, token)
        if session is None:
            if on_rejected is not None:
                on_rejected(entry.name)
            return None
        # The registry key, which later requests hint and dispatch on.
        return keyed_identity(session, entry.name), entry.name

    return scan_session_providers(
        provider_hint, _call, phase=phase, log=log, on_unreachable=on_unreachable)
