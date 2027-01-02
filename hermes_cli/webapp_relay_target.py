"""The Webapp proxy's async view of :mod:`hermes_cli.gateway_connections_reach`.

That module answers, per saved connection, where to dial and with which credentials, exactly as
native Desktop sends them (session token, refreshed native bearer, SSH tunnel). It blocks for as
long as the gateway takes to answer (token refresh, tunnel start: an SSH connect waits out its 15 s
timeout), so every call here runs on this module's own pool, never the loop's default executor
this gateway's own sockets and routes share. Requests for one connection that arrive while its
target is being resolved wait for that resolution rather than each queueing another.
"""
from __future__ import annotations

import asyncio
import contextvars
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from hermes_cli import gateway_connections as store
from hermes_cli import gateway_connections_oauth as oauth
from hermes_cli import gateway_connections_reach as reach
from hermes_cli.gateway_connections_ssh_transport import SshReachError

#: The socket that opens only with a ticket of its own (``web_session_sockets.HOST_TERMINAL_SOCKET``).
_OWN_TICKET_PATHS = {"/api/host-terminal": "host-terminal"}
#: What resolving a saved connection can refuse with: a reason the browser is shown.
_REACH_ERRORS = (store.ConnectionStoreError, oauth.NotSignedIn, oauth.OAuthSignInError, SshReachError)
_POOL: Optional[ThreadPoolExecutor] = None
_POOL_LOCK = threading.Lock()
_resolving: dict[tuple[str, str, bool, str], Future] = {}
_resolving_lock = threading.Lock()


def _get_pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="gateway-reach")
    return _POOL


class Unreachable(LookupError):
    """The connection exists but cannot be reached now (not signed in, no tunnel, no credential)."""


class Asleep(Unreachable):
    """A background request to a sleeping Hermes Cloud machine: not sent, so it is not woken."""


class SignInRequired(Unreachable):
    """The portal refused this install's Nous login a machine pass: only a new Nous sign-in helps
    (a login made before the Cloud consent lacks the scope; an expired or team-less one). *reason*
    is the portal's code, so the browser words the prompt for the cause."""

    def __init__(self, message: str, reason: str = ""):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class Target:
    connection_id: str
    label: str
    base_url: str
    headers: dict[str, str] = field(default_factory=dict)
    #: The viewer a Hermes Cloud machine's pass was minted for (``passes.actor_of``): its socket
    #: tickets are minted with a pass for that same viewer.
    actor_token: str = field(default="", repr=False)

    @property
    def bearer(self) -> str:
        return self.headers.get("Authorization", "").removeprefix("Bearer ")


def _entry(connection_id: str) -> Optional[dict]:
    return store.find_connection(connection_id)


def entry_url(connection_id: str) -> Optional[str]:
    """What *connection_id* names now (its URL, or its SSH host), or None once it is removed."""
    entry = _entry(connection_id)
    return (entry.get("url") or entry.get("host") or entry["id"]) if entry else None


def _resolve(connection_id: str, rejected_token: str, background: bool, actor_token: str = "") -> Optional[Target]:
    entry = _entry(connection_id)
    if entry is None or entry["kind"] == "local":
        return None
    try:
        base_url, headers = reach.resolve_target(connection_id, rejected_token=rejected_token, background=background,
                                                 actor_token=actor_token)
    except store.NoSuchConnection:
        return None
    except Exception as exc:
        passes_mod = sys.modules.get("hermes_cli.cloud_agents.passes")
        if passes_mod is not None:
            if isinstance(exc, passes_mod.MachineAsleep):
                raise Asleep(str(exc)) from exc
            if isinstance(exc, passes_mod.PassRefused):
                from hermes_cli.cloud_agents.state import SIGN_IN_REFUSAL_CODES as _SIGN_IN_CODES
                if exc.code in _SIGN_IN_CODES:
                    raise SignInRequired(str(exc), exc.code) from exc
                raise Unreachable(str(exc)) from exc
        if isinstance(exc, _REACH_ERRORS):
            raise Unreachable(str(exc)) from exc
        raise
    if not any(k in headers for k in ("Authorization", reach.SESSION_TOKEN_HEADER)):
        raise Unreachable(f"{entry['label']} has no saved credential. Edit it in Settings → Gateways.")
    return Target(connection_id=connection_id, label=entry["label"], base_url=base_url, headers=headers,
                  actor_token=actor_token)


def _submit(fn, *args) -> Future:
    return _get_pool().submit(contextvars.copy_context().run, fn, *args)


def _settled(key: tuple[str, str, bool, str], done: Future) -> None:
    with _resolving_lock:
        if _resolving.get(key) is done:
            del _resolving[key]


async def resolve_target(connection_id: str, *, rejected: Optional[Target] = None,
                         background: bool = False, actor_token: str = "") -> Optional[Target]:
    """*connection_id*'s target; None for no such saved connection or this machine's own (``local``).
    With *rejected* (the target the remote just answered 401), one forced sign-in refresh. With
    *background* (no user asked: ``X-Hermes-Background: 1``), a sleeping Cloud machine raises
    :class:`Asleep` instead of being woken. *actor_token*: the viewer a Hermes Cloud machine's pass is
    minted for, part of the key so one viewer never joins another's resolution. A caller that arrives
    while the same resolution is in flight gets its answer."""
    key = (connection_id, rejected.bearer if rejected else "", background, actor_token)
    with _resolving_lock:
        work = _resolving.get(key)
        started = work is None
        if started:
            work = _resolving[key] = _submit(_resolve, *key)
    if started:
        work.add_done_callback(lambda done: _settled(key, done))
    # Shielded: one caller giving up must not cancel the resolution the others wait on.
    return await asyncio.shield(asyncio.wrap_future(work))


def _socket_credential(target: Target, path: str) -> tuple[str, str]:
    own = _OWN_TICKET_PATHS.get(path)
    if own is not None:
        import httpx
        with httpx.Client(timeout=8.0, trust_env=False, follow_redirects=False) as client:
            response = client.post(f"{target.base_url}/api/webapp/socket-ticket?socket={own}", headers=target.headers)
        ticket = response.json().get("ticket") if response.status_code == 200 else None
        if not isinstance(ticket, str) or not ticket:
            raise Unreachable(f"{target.label} did not issue a {own} ticket ({response.status_code}).")
        return "ticket", ticket
    try:
        ticket = reach.mint_ws_ticket(target.connection_id, for_base_url=target.base_url,
                                      actor_token=target.actor_token)
    except _REACH_ERRORS as exc:
        raise Unreachable(str(exc)) from exc
    if ticket:
        return "ticket", ticket
    return "token", target.headers.get(reach.SESSION_TOKEN_HEADER, "")


def _plugin_socket_credential(target: Target, plugin_name: str, profile: Optional[str] = None) -> tuple[str, str]:
    """Mint a scoped plugin WebSocket ticket on *target* when it supports ``socket=plugin``
    (preserving :func:`reach.mint_plugin_ws_ticket`'s OAuth 401 refresh-and-retry and gateway
    address check), else fall back to the remote's existing socket credential."""
    try:
        ticket = reach.mint_plugin_ws_ticket(
            target.connection_id,
            plugin_name,
            profile=profile,
            for_base_url=target.base_url,
            actor_token=target.actor_token,
        )
    except (store.NoSuchConnection, *_REACH_ERRORS) as exc:
        raise Unreachable(str(exc)) from exc
    if ticket:
        return "subprotocol", ticket
    return _socket_credential(target, f"/api/plugins/{plugin_name}/")


async def socket_credential(target: Target, path: str) -> tuple[str, str]:
    """The ``(query name, value)`` that opens *path*'s socket on *target* for one dial: the session
    token (token mode, SSH), or a one-use ticket (oauth mode, and the host terminal everywhere)."""
    return await asyncio.wrap_future(_submit(_socket_credential, target, path))


async def plugin_socket_credential(target: Target, plugin_name: str, profile: Optional[str] = None) -> tuple[str, str]:
    """The ``("subprotocol" | "ticket" | "token", value)`` credential that opens a relayed plugin
    WebSocket on *target* for *plugin_name*."""
    return await asyncio.wrap_future(_submit(_plugin_socket_credential, target, plugin_name, profile))
