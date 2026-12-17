"""Per-device sign-in grants on this listener: who is viewing, and revoking one device alone.

Every sign-in this listener completes for one device (a native app's RFC 8252 sign-in at
``/auth/native/token``, or a browser's cookie login) becomes a *grant*: an opaque id, the device's
own label (``X-Hermes-Device-Name``, else its User-Agent), the signed-in account and provider, its
scope, and when and from where it last made contact. A refresh rotates the grant's tokens and keeps
the grant. Only digests of the tokens are indexed; the refresh token itself stays in this process's
memory so a revoke can also ask the provider to end it (``DashboardAuthProvider.revoke_session``).

:func:`revoke` ends one grant without touching the others: every token it ever held is refused from
then on (bearer, cookie, socket ``?token=``, socket tickets it minted, ``/auth/native/refresh``) and
every socket it opened is closed with ``web_session_sockets.SIGNED_OUT_CODE``. Sockets of other
grants, the agent runs they watch and the machine's connection registry are untouched.

A credential every device shares (the deployment session token, the loopback browser credential)
is never a grant: revoking it would sign every device out, so :func:`provider_capabilities` says so
and the only remedy stays rotating it (``hermes webapp --sign-out``). The inventory lives in memory:
after a restart it starts empty and previously issued tokens keep working until they expire.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import secrets
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Optional

_log = logging.getLogger(__name__)

DEVICE_HEADER = "x-hermes-device-name"
#: Ticket ``extra`` key carrying the grant a socket ticket was minted under.
TICKET_KEY = "viewer_grant"
_MAX_LABEL = 80
#: Bound on remembered grants (revoked ones are kept so their tokens stay refused).
_MAX_GRANTS = 512
#: Shared credentials: one secret every device holds, so no single device can be revoked.
_SHARED_PROVIDERS = {
    "session-token": "Every device signs in with the same deployment session token, so one device "
                     "cannot be revoked alone. Rotate the token to sign every device out.",
}


@dataclass
class _Grant:
    id: str
    device: str
    kind: str  # "native-app" | "browser"
    provider: str
    user: str
    created_at: int
    last_contact: int
    last_ip: str
    refresh_token: str = ""
    revoked_at: int = 0
    digests: set[str] = field(default_factory=set)
    sockets: dict[int, tuple[Any, Any]] = field(default_factory=dict)  # id -> (weakref, loop)


_lock = threading.Lock()
_grants: dict[str, _Grant] = {}
_by_digest: dict[str, str] = {}


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _label(request) -> str:
    headers = getattr(request, "headers", None) or {}
    raw = (headers.get(DEVICE_HEADER) or headers.get("user-agent") or "").strip()
    cleaned = "".join(ch for ch in raw if ch.isprintable())[:_MAX_LABEL]
    return cleaned or "Unknown device"


def _ip(request) -> str:
    client = getattr(request, "client", None)
    return getattr(client, "host", "") or ""


def _prune_locked() -> None:
    if len(_grants) <= _MAX_GRANTS:
        return
    for grant in sorted(_grants.values(), key=lambda g: g.last_contact)[: len(_grants) - _MAX_GRANTS]:
        if not grant.revoked_at:  # revoked grants stay so their tokens stay refused
            _forget_locked(grant)


def _forget_locked(grant: _Grant) -> None:
    _grants.pop(grant.id, None)
    for d in grant.digests:
        _by_digest.pop(d, None)


def issue(request, session, *, kind: str) -> Optional[str]:
    """Record a sign-in this listener just completed for one device; returns its grant id. Shared
    credentials are never recorded."""
    provider = getattr(session, "provider", "") or ""
    if provider in _SHARED_PROVIDERS or not (session.access_token or session.refresh_token):
        return None
    now = int(time.time())
    grant = _Grant(
        id=secrets.token_urlsafe(9), device=_label(request), kind=kind, provider=provider,
        user=session.email or session.display_name or session.user_id, created_at=now,
        last_contact=now, last_ip=_ip(request), refresh_token=session.refresh_token or "")
    with _lock:
        _grants[grant.id] = grant
        _link_locked(grant, session)
        _prune_locked()
    return grant.id


def _link_locked(grant: _Grant, session) -> None:
    for token in (session.access_token, session.refresh_token):
        if token:
            d = _digest(token)
            grant.digests.add(d)
            _by_digest[d] = grant.id


def rotate(old_refresh_token: str, session) -> None:
    """A refresh rotated *old_refresh_token* into *session*: the grant keeps its id and gains the
    new tokens (the old ones stay linked, so a revoke refuses them as well)."""
    if not old_refresh_token:
        return
    with _lock:
        grant = _grants.get(_by_digest.get(_digest(old_refresh_token), ""))
        if grant is None or grant.revoked_at:
            return
        _link_locked(grant, session)
        grant.refresh_token = session.refresh_token or grant.refresh_token
        grant.last_contact = int(time.time())


def grant_of(token: str) -> Optional[str]:
    """The live grant id *token* belongs to, or None."""
    if not token:
        return None
    with _lock:
        grant = _grants.get(_by_digest.get(_digest(token), ""))
        return grant.id if grant is not None and not grant.revoked_at else None


def refused(*tokens: Optional[str]) -> bool:
    """Whether any of *tokens* belongs to a revoked grant."""
    with _lock:
        for token in tokens:
            if token:
                grant = _grants.get(_by_digest.get(_digest(token), ""))
                if grant is not None and grant.revoked_at:
                    return True
    return False


def grant_refused(grant_id: Optional[str]) -> bool:
    """Whether grant *grant_id* (as carried by a socket ticket) was revoked."""
    if not grant_id:
        return False
    with _lock:
        grant = _grants.get(grant_id)
        return grant is not None and bool(grant.revoked_at)


def touch(token: str, request=None) -> None:
    """Record contact by the grant *token* belongs to."""
    if not token:
        return
    with _lock:
        grant = _grants.get(_by_digest.get(_digest(token), ""))
        if grant is not None and not grant.revoked_at:
            grant.last_contact = int(time.time())
            if request is not None and (ip := _ip(request)):
                grant.last_ip = ip


def track_socket(ws, grant_id: Optional[str]) -> None:
    """Keep live socket *ws*, opened under *grant_id*, so revoking that grant closes it."""
    if not grant_id:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    with _lock:
        grant = _grants.get(grant_id)
        if grant is None:
            return
        for key in [k for k, (ref, _l) in grant.sockets.items() if ref() is None]:
            del grant.sockets[key]
        grant.sockets[id(ws)] = (weakref.ref(ws), loop)
        grant.last_contact = int(time.time())
        revoked = bool(grant.revoked_at)
    if revoked:
        _close_on(ws, loop)


async def _close(ws) -> None:
    from starlette.websockets import WebSocketDisconnect

    from hermes_cli.web_session_sockets import SIGNED_OUT_CODE
    with contextlib.suppress(RuntimeError, OSError, WebSocketDisconnect):
        await ws.close(code=SIGNED_OUT_CODE, reason="Device access revoked")


def _close_on(ws, loop) -> bool:
    if loop.is_closed():
        return False
    asyncio.run_coroutine_threadsafe(_close(ws), loop)
    return True


def revoke(grant_id: str) -> Optional[dict[str, Any]]:
    """Revoke one grant: refuse its tokens, close its sockets, ask its provider to end the refresh
    token. None when no such grant exists. Idempotent."""
    with _lock:
        grant = _grants.get(grant_id)
        if grant is None:
            return None
        grant.revoked_at = grant.revoked_at or int(time.time())
        live = [(ws, loop) for ref, loop in grant.sockets.values() if (ws := ref()) is not None]
        grant.sockets.clear()
        refresh_token, grant.refresh_token = grant.refresh_token, ""
        provider_name = grant.provider
    closed = sum(_close_on(ws, loop) for ws, loop in live)
    if refresh_token:
        _revoke_at_provider(provider_name, refresh_token)
    _log.info("Revoked device grant %s; closing %d sockets", grant_id, closed)
    return {"id": grant_id, "closed_sockets": closed}


def _revoke_at_provider(name: str, refresh_token: str) -> None:
    from hermes_cli.dashboard_auth import get_provider
    from hermes_cli.dashboard_auth.refresh_singleflight import forget as forget_refresh

    forget_refresh(refresh_token)  # a cached rotation of this grant must not be replayed
    provider = get_provider(name)
    if provider is None:
        return
    try:
        provider.revoke_session(refresh_token=refresh_token)
    except Exception:  # health: allow BLE001 -- best-effort by contract; the local refusal holds
        _log.warning("Provider %s failed to revoke a device grant", name, exc_info=True)


def inventory() -> list[dict[str, Any]]:
    """Every recorded grant, newest contact first; never a token."""
    with _lock:
        rows = []
        for g in _grants.values():
            open_sockets = sum(1 for ref, _l in g.sockets.values() if ref() is not None)
            rows.append({
                "id": g.id, "device": g.device, "kind": g.kind, "provider": g.provider,
                "user": g.user, "scope": "full access as the signed-in account",
                "created_at": g.created_at, "last_contact": g.last_contact, "last_ip": g.last_ip,
                "open_sockets": open_sockets, "revoked": bool(g.revoked_at),
                "revoked_at": g.revoked_at or None})
    return sorted(rows, key=lambda r: r["last_contact"], reverse=True)


def provider_capabilities() -> list[dict[str, Any]]:
    """Per registered auth provider: whether its sign-ins can be revoked one device at a time."""
    from hermes_cli.dashboard_auth.registry import list_provider_entries

    out = []
    for entry in list_provider_entries():
        provider = entry.provider
        if entry.name in _SHARED_PROVIDERS:
            out.append({"provider": entry.name, "individual_revocation": False,
                        "reason": _SHARED_PROVIDERS[entry.name]})
        elif not getattr(provider, "supports_session", True):
            out.append({"provider": entry.name, "individual_revocation": False,
                        "reason": "Machine credential with no device sign-in."})
        else:
            out.append({"provider": entry.name, "individual_revocation": True, "reason": ""})
    return out


def _reset_for_tests() -> None:
    with _lock:
        _grants.clear()
        _by_digest.clear()
