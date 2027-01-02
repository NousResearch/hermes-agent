"""Browser sockets the dashboard session token opens, and how they end when it is replaced.

A browser on the loopback Webapp never puts the session token in a socket URL. An authenticated
request mints a one-use ticket for one socket instead: ``GATEWAY_SOCKET`` (``/api/ws``),
``HOST_TERMINAL_SOCKET`` (``/api/host-terminal``) or one of ``AUDIO_SOCKETS`` (the voice streams). A
ticket named for one socket opens no other, and the host terminal opens only with its own ticket. A
ticket minted with the session token records that browser credential's generation
(``hermes_cli.browser_credential``) as ``session_token`` and opens nothing once the credential is
replaced, nor behind the sign-in gate.

Behind the sign-in gate the Webapp's browsers sign in instead, and each login is bound to the browser
credential (``hermes_cli.webapp_sign_in``): a ticket such a login mints records the credential's
generation as ``sign_in`` and likewise opens nothing once it is replaced.

Every socket the browser credential admits, directly or through such a ticket, is tracked here under
that generation until it ends; ``close_all``, which ``browser_credential.rotate`` runs when ``hermes
webapp --sign-out`` replaces the credential, closes them all at once. Native sign-ins are tracked
separately under their own login. Other grants and standalone dashboard logins are not tracked.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import threading
import weakref
from typing import Any, Optional

from fastapi import HTTPException
from starlette.websockets import WebSocketDisconnect

from hermes_cli import browser_credential
from hermes_cli.webapp_sign_in import is_current as _admission_current
from hermes_cli.web_server_boundary import (
    _PLUGIN_WS_PROTOCOL,
    _PLUGIN_WS_TICKET_PROTOCOL_PREFIX,
    _plugin_ws_ticket_from_subprotocol,
)

_log = logging.getLogger(__name__)

GATEWAY_SOCKET = "gateway"
HOST_TERMINAL_SOCKET = "host-terminal"
#: The voice streams beside ``/api/ws``, each named for its route ``/api/audio/<name>``.
SPEAK_STREAM_SOCKET = "speak-stream"
TRANSCRIBE_STREAM_SOCKET = "transcribe-stream"
AUDIO_SOCKETS = frozenset({SPEAK_STREAM_SOCKET, TRANSCRIBE_STREAM_SOCKET})
#: A socket the Webapp's proxy opens to a saved gateway connection (``web_routers.webapp_relay_proxy``).
RELAY_SOCKET = "relay"
#: A browser plugin WebSocket under ``/api/plugins/<name>/...`` (``PluginApiWebSocketGate``).
PLUGIN_SOCKET = "plugin"
#: Live CDP browser screen viewer stream (``/api/browser/ws``).
BROWSER_SCREEN_SOCKET = "browser-screen"
#: Sockets that open only with a ticket minted for them, never with a standing credential.
OWN_TICKET_SOCKETS = frozenset({HOST_TERMINAL_SOCKET, RELAY_SOCKET, PLUGIN_SOCKET, BROWSER_SCREEN_SOCKET})
#: Maximum tickets one batched ``POST /api/webapp/socket-ticket`` request may mint.
MAX_BATCH_TICKETS = 64
#: Upper bound on the JSON body for a batched ``POST /api/webapp/socket-ticket`` request.
#: A 64-entry ``{"sockets": ["transcribe-stream", ...]}`` payload is ~1.4 KiB; 8 KiB leaves
#: ample headroom without buffering an unbounded request body on either the route or drain gate.
MAX_BATCH_TICKET_BODY_BYTES = 8 * 1024
#: What a signed-out tab's sockets are closed with: the same code a refused credential gets.
SIGNED_OUT_CODE = 4401
_PLUGIN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class BatchTicketParseError(ValueError):
    """Structured refusal from :func:`parse_socket_ticket_batch`."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def parse_socket_ticket_batch(raw: bytes, default_socket: str = "") -> list[str] | None:
    """Parse a batched ``POST /api/webapp/socket-ticket`` body into socket names, or None if empty.

    Accepts ``{"sockets": [name, ...]}`` or ``{"socket": name, "count": n}`` (where ``socket``
    defaults to *default_socket* when omitted or empty). Enforces :data:`MAX_BATCH_TICKET_BODY_BYTES`
    (413) and :data:`MAX_BATCH_TICKETS` (429, checked on ``count`` before materialising a list),
    raising :class:`BatchTicketParseError` for any malformed or oversized request.
    """
    if not raw:
        return None
    if len(raw) > MAX_BATCH_TICKET_BODY_BYTES:
        raise BatchTicketParseError(413, f"Batch ticket body exceeds {MAX_BATCH_TICKET_BODY_BYTES} bytes")
    try:
        body = json.loads(raw)
    except ValueError as exc:
        raise BatchTicketParseError(400, "Batch ticket body is not JSON") from exc
    if not isinstance(body, dict):
        raise BatchTicketParseError(400, "Batch ticket body must be an object")
    if not body:  # Pre-batch clients post ``{}``; it still means the single-ticket request.
        return None
    count, names = body.get("count"), body.get("sockets")
    if count is not None:
        if names is not None:
            raise BatchTicketParseError(400, "Batch ticket takes {sockets: [...]} or {socket, count}, not both")
        if type(count) is not int or count < 1:
            raise BatchTicketParseError(400, "count must be a positive integer")
        if count > MAX_BATCH_TICKETS:
            raise BatchTicketParseError(429, f"at most {MAX_BATCH_TICKETS} tickets per request")
        target = body.get("socket")
        if target is None or target == "":
            target = default_socket
        if not isinstance(target, str) or not target:
            raise BatchTicketParseError(400, "Unknown socket")
        return [target] * count
    if not isinstance(names, list) or not names:
        raise BatchTicketParseError(400, "Batch ticket needs {sockets: [...]} or {socket, count}")
    if len(names) > MAX_BATCH_TICKETS:
        raise BatchTicketParseError(429, f"at most {MAX_BATCH_TICKETS} tickets per request")
    if not all(isinstance(name, str) and name for name in names):
        raise BatchTicketParseError(400, "Unknown socket")
    return names

_lock = threading.Lock()
_live: dict[int, tuple[weakref.ref, asyncio.AbstractEventLoop, str]] = {}
_admitted_history: weakref.WeakKeyDictionary[object, str] = weakref.WeakKeyDictionary()


def ticket_refusal(info: dict[str, Any], socket: Optional[str], *, auth_required: bool) -> Optional[str]:
    """Why a redeemed ticket may not open *socket*, or None when it may.

    A ticket named for a socket opens only that socket; an unnamed ticket opens any socket except
    one that takes only its own ticket. A ticket minted under the browser credential (with the
    session token, or by a Webapp login bound to it) opens nothing once that credential is replaced,
    and one minted with the session token opens nothing behind the sign-in gate.
    """
    named = info.get("socket")
    if named != socket and (named is not None or socket in OWN_TICKET_SOCKETS):
        return f"ticket for {named or 'any socket'} presented to {socket or 'an unnamed socket'}"
    granted = admitted_with(info)
    if granted is not None and not _admission_current(granted):
        return "ticket minted under a browser credential that has since been replaced"
    if auth_required and info.get("session_token") is not None:
        return "ticket minted with the session token, which opens nothing behind the sign-in gate"
    return None


def admitted_with(info: dict[str, Any]) -> Optional[str]:
    """The browser credential generation a redeemed ticket was minted under, which its socket is
    tracked under; None when it was minted with another credential."""
    return info.get("session_token") or info.get("sign_in") or info.get("admitted_with")


def track(ws, admitted_with: str) -> None:
    """Keep *ws*, admitted under the browser credential generation *admitted_with*, until it ends.

    A socket admitted while that credential was being replaced closes at once, so ``close_all``
    never misses one.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:  # judged outside a server loop: no live socket to close later
        return
    with _lock:
        # Ended sockets are dropped here rather than from a weakref callback, which garbage
        # collection could run while this thread already holds the lock.
        for key in [key for key, (ref, *_rest) in _live.items() if ref() is None]:
            del _live[key]
        _live[id(ws)] = (weakref.ref(ws), loop, admitted_with)
        try:
            _admitted_history[ws] = admitted_with
        except TypeError:
            with contextlib.suppress(AttributeError, TypeError):
                ws._hermes_admitted_with = admitted_with
    if not _admission_current(admitted_with):
        _close_on(ws, loop)


def admission_of(ws) -> Optional[str]:
    """The browser credential generation live socket *ws* was tracked under, or None when signing
    out does not close it. A socket it opens on the browser's behalf (a screen viewer) records the
    same one."""
    with _lock:
        entry = _live.get(id(ws))
    return entry[2] if entry is not None and entry[0]() is ws else None


def original_admission_of(ws) -> Optional[str]:
    """The browser credential generation *ws* was admitted under, preserved even after ``close_all``
    clears ``_live`` during credential rotation so in-flight RPCs cannot mint untagged tickets."""
    if ws is None:
        return None
    if (live := admission_of(ws)) is not None:
        return live
    with _lock:
        try:
            recorded = _admitted_history.get(ws)
        except TypeError:
            recorded = None
    if recorded is not None:
        return recorded
    fallback = getattr(ws, "_hermes_admitted_with", None)
    return fallback if isinstance(fallback, str) else None


async def _close(ws) -> None:
    # The socket may already be closing or gone; it ends either way.
    with contextlib.suppress(RuntimeError, OSError, WebSocketDisconnect):
        await ws.close(code=SIGNED_OUT_CODE, reason="Signed out")


def _close_on(ws, loop: asyncio.AbstractEventLoop) -> bool:
    if loop.is_closed():
        return False
    asyncio.run_coroutine_threadsafe(_close(ws), loop)
    return True


def close_all(login: str | None = None) -> int:
    """Close the named native login or every socket the browser admitted directly, by ticket or through
    a login bound to it, each on its own event loop. Safe from any thread; returns how many were
    asked to close."""
    with _lock:
        keys = [key for key, (_, _, binding) in _live.items()
                if (binding == login if login else not binding.startswith("native:"))]
        live = [_live.pop(key) for key in keys]
    closing = sum(_close_on(ws, loop) for ref, loop, _digest in live if (ws := ref()) is not None)
    _log.info("Closing %d sockets at sign-out", closing)
    return closing


def validate_plugin_id(plugin: Optional[str]) -> Optional[str]:
    """Return a validated plugin namespace id, or None when absent/malformed."""
    if not isinstance(plugin, str) or ".." in plugin or not _PLUGIN_ID_RE.fullmatch(plugin):
        return None
    return plugin


def authenticate_plugin_ws(ws) -> Optional[dict[str, Any]]:
    """The principal :func:`redeem_plugin_ws_ticket` stamped for this plugin socket, or None."""
    return _plugin_ws_state(ws, "plugin_ws_ticket_principal")


#: The ``scope["state"]`` key holding the principal ``PluginApiWebSocketGate`` admitted a plugin
#: socket on (empty for the session token, which names no one).
GATE_PRINCIPAL = "plugin_ws_gate_principal"


def gate_admitted_plugin_ws(ws) -> Optional[dict[str, Any]]:
    """The principal the plugin gate admitted this ``/api/plugins/`` socket on, or None."""
    return _plugin_ws_state(ws, GATE_PRINCIPAL)


def _plugin_ws_state(ws, key: str) -> Optional[dict[str, Any]]:
    from starlette._utils import get_route_path

    scope = getattr(ws, "scope", None)
    path = get_route_path(scope) if isinstance(scope, dict) and "path" in scope else ws.url.path
    if not path.startswith("/api/plugins/"):
        return None
    state = getattr(ws, "state", None)
    return getattr(state, key, None) if state is not None else None


def _plugin_ticket_profile_matches(ws, profile_home: Optional[str]) -> bool:
    """True when every ``?profile=`` query selector on *ws* agrees with *profile_home*."""
    if not profile_home:
        return True
    from hermes_cli.config import get_process_hermes_home
    from hermes_cli.web_server_cron import _cron_profile_home
    from hermes_cli.web_server_profiles import _is_current_profile
    from hermes_constants import hermes_home_key

    expected = hermes_home_key(profile_home)
    for value in ws.query_params.getlist("profile"):
        if _is_current_profile(value):
            resolved = get_process_hermes_home()
        else:
            try:
                _name, resolved = _cron_profile_home(value)
            except HTTPException:
                return False
        if hermes_home_key(resolved) != expected:
            return False
    return True


def absent_origin_is_native(ws) -> bool:
    """True when a WS upgrade omits ``Origin`` in a shape no browser page produces
    (``Sec-Fetch-Site`` absent or ``["none"]``, matching ``cookie_origin_is_allowed``)."""
    return not ws.headers.getlist("origin") and ws.headers.getlist("sec-fetch-site") in ([], ["none"])


def redeem_plugin_ws_ticket(ws, plugin_name: str, *, auth_required: bool) -> tuple[Optional[dict[str, Any]], int, str]:
    """Validate and consume a plugin WS subprotocol ticket once.

    Returns ``(info, 0, "")`` on admission, or ``(None, close_code, close_reason)`` on refusal.
    """
    from hermes_cli.dashboard_auth.ws_tickets import TicketInvalid, consume_ticket
    from hermes_cli.web_server_chat import _audit_ws_rejection

    def _reject(reason: str, code: int = 4401, close_reason: str = "auth: ticket_invalid") -> tuple[None, int, str]:
        if auth_required:
            _audit_ws_rejection(ws, reason)
        return None, code, close_reason

    ticket, proto_reason = _plugin_ws_ticket_from_subprotocol(ws)
    if proto_reason != "ok":
        return _reject("plugin ticket subprotocol malformed")
    if not (ws.headers.get("origin") or "").strip() and not absent_origin_is_native(ws):
        return _reject("plugin ticket requires browser Origin", code=4403, close_reason="origin_missing")
    if "token" in ws.query_params or "ticket" in ws.query_params or "relay_ticket" in ws.query_params:
        return _reject("url credential forbidden with plugin ticket", close_reason="auth: url_credential_forbidden")
    try:
        info = consume_ticket(ticket)
    except TicketInvalid as exc:
        return _reject(str(exc))
    refusal = ticket_refusal(info, PLUGIN_SOCKET, auth_required=auth_required)
    if refusal is not None:
        return _reject(refusal)
    if info.get("provider") in ("bot-desktop", "browser-screen"):
        return _reject("viewer ticket presented as a plugin socket")
    if info.get("plugin") != plugin_name:
        return _reject(f"plugin ticket for {info.get('plugin')!r} presented to {plugin_name!r}",
                       close_reason="auth: plugin_scope_mismatch")
    if not _plugin_ticket_profile_matches(ws, info.get("profile_home")):
        return _reject("plugin ticket profile mismatch", close_reason="auth: profile_scope_mismatch")
    return info, 0, ""


def strip_plugin_ticket_scope(scope: dict[str, Any]) -> dict[str, Any]:
    """Copy ASGI *scope* with the secret ``hermes-plugin-ticket.`` subprotocol removed so plugin
    handlers never observe or echo the single-use ticket credential."""
    kept_subprotocols = [
        proto for proto in (scope.get("subprotocols") or ())
        if not str(proto).startswith(_PLUGIN_WS_TICKET_PROTOCOL_PREFIX)
    ]
    new_headers = []
    for raw_name, raw_value in scope.get("headers") or ():
        if raw_name.lower() == b"sec-websocket-protocol":
            parts = [
                part.strip() for part in raw_value.decode("latin-1").split(",")
                if part.strip() and not part.strip().startswith(_PLUGIN_WS_TICKET_PROTOCOL_PREFIX)
            ]
            if parts:
                new_headers.append((raw_name, ", ".join(parts).encode("latin-1")))
            continue
        new_headers.append((raw_name, raw_value))
    new_scope = dict(scope)
    new_scope["subprotocols"] = kept_subprotocols
    new_scope["headers"] = new_headers
    return new_scope


class _TrackedPluginSocket:
    """Handle tracked by :func:`track` so browser sign-out closes live plugin WebSockets."""

    def __init__(self, send) -> None:
        self._send = send
        self.closed = False

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self.closed:
            return
        self.closed = True
        await self._send({"type": "websocket.close", "code": code, "reason": reason})


def wrap_plugin_ws_send(send):
    """Wrap ASGI *send* so plugin ``ws.accept()`` negotiates ``hermes-plugin-v1`` without echoing
    a ticket protocol, and return ``(wrapped_send, tracked_socket)`` for sign-out tracking."""
    tracked = _TrackedPluginSocket(send)

    async def wrapped(message: dict[str, Any]) -> None:
        msg_type = message.get("type")
        if msg_type == "websocket.accept":
            sub = message.get("subprotocol")
            if not sub or str(sub).startswith(_PLUGIN_WS_TICKET_PROTOCOL_PREFIX):
                message = {**message, "subprotocol": _PLUGIN_WS_PROTOCOL}
        elif msg_type == "websocket.close":
            tracked.closed = True
        await send(message)

    return wrapped, tracked


browser_credential.on_rotate("sockets", close_all)
