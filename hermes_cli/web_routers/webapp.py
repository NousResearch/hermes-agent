"""Webapp-only routes: the host terminal (loopback or authenticated binds), the
one-use ticket each browser socket dial mints (``/api/webapp/socket-ticket?socket=`` for
``/api/ws`` on this same origin, the host terminal and each voice stream), and the one-use
handoffs (child window, auto-opened launch tab) for the private, loopback Webapp session."""
from __future__ import annotations

import json
import logging
import os
import secrets
import sys
import threading
import time
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse

from gateway.platforms._shared import loopback_peer_uid
from hermes_cli.dashboard_auth.request_utils import _http_origin
from hermes_cli.web_server_surface import policy, private_launch
from hermes_cli.web_session_sockets import (
    BatchTicketParseError, GATEWAY_SOCKET, HOST_TERMINAL_SOCKET, MAX_BATCH_TICKET_BODY_BYTES,
    PLUGIN_SOCKET, RELAY_SOCKET, SPEAK_STREAM_SOCKET, TRANSCRIBE_STREAM_SOCKET,
    parse_socket_ticket_batch, validate_plugin_id)

_log = logging.getLogger("hermes_cli.web_server")
router = APIRouter()
WINDOW_TICKET_TTL_SECONDS = 30
#: A sandboxed (snap/Flatpak) browser's cold start can take several seconds to reach the page.
LAUNCH_TICKET_TTL_SECONDS = 60
_MAX_WINDOW_TICKETS = 128
_ticket_lock = threading.Lock()
#: Who a socket opened with the loopback session token is (``chat_ws.gateway_ws`` gives a
#: ``?token=`` socket the same identity, and REST mutations are forwarded as it).
SESSION_TOKEN_OWNER = {"user_id": "legacy-token-owner", "provider": "session-token", "issuer": ""}


def _require_private_webapp(request: Request) -> None:
    if not private_launch(request.app.state):
        raise HTTPException(404, "Private Webapp window handoff is unavailable")


@router.websocket("/api/host-terminal")
async def host_terminal_ws(ws: WebSocket) -> None:
    from hermes_cli import web_host_terminal
    from hermes_cli.web_host_terminal_sessions import host_terminal
    from hermes_cli.web_server_chat import _PTY_BRIDGE_AVAILABLE, PtyUnavailableError, _pty_fail, _ws_gate

    gate = await _ws_gate(ws, HOST_TERMINAL_SOCKET)
    if gate is None:
        return
    peer, mode, cred = gate
    if not web_host_terminal.request_allowed():
        await ws.close(code=4403, reason="host terminal requires an authenticated or loopback listener")
        return
    # A ticket offered as a subprotocol (native Desktop's dial) selects the stable public one; the
    # ticket-bearing protocol is never reflected back.
    await ws.accept(subprotocol=getattr(ws, "_hermes_ws_subprotocol", None))
    _log.info("host terminal accepted peer=%s mode=%s cred=%s", peer, mode, cred)
    if not _PTY_BRIDGE_AVAILABLE:
        await _pty_fail(
            ws, PtyUnavailableError("Pseudo-terminal support is not installed on this host."), surface="Terminal")
        return
    await host_terminal(ws)


def _mint_handoff_ticket(state, ttl: float, *, launch: bool, login_uid: int | None = None) -> str:
    """One-use ticket that ``/webapp/window-session`` exchanges for this start's session token. The store
    keeps ``(expiry, browser credential generation, launch, login_uid)``, never the credential itself."""
    from hermes_cli import browser_credential

    now = time.monotonic()
    with _ticket_lock:
        tickets = getattr(state, "webapp_window_tickets", {})
        tickets = {key: value for key, value in tickets.items()
                   if value[0] > now and browser_credential.is_current(value[1])}
        state.webapp_window_tickets = tickets
        if len(tickets) >= _MAX_WINDOW_TICKETS:
            raise HTTPException(429, "Too many pending Webapp windows; try again shortly")
        ticket = secrets.token_urlsafe(32)
        tickets[ticket] = (now + ttl, browser_credential.generation(), launch, login_uid)
    return ticket


def mint_launch_ticket(state, login_uid: int | None = None) -> str:
    """Ticket for the browser the server opens itself: a launcher's argv carries this, not the token.
    *login_uid* (``gateway_runtime_discovery.login_session_uid``) is the one other OS user who may spend it."""
    return _mint_handoff_ticket(state, LAUNCH_TICKET_TTL_SECONDS, launch=True, login_uid=login_uid)


def launch_link(origin: str, ticket: str, query: str = "") -> str:
    """The launch page at *origin* that spends *ticket* and opens the app at *query*: both ride the
    fragment, which the browser never sends to a server."""
    fragment = urlencode({"ticket": ticket, **({"query": query} if query else {})})
    return f"{origin}/webapp/launch#{fragment}"


def launch_url(state, origin: str, query: str = "", *, checked: bool, login_uid: int | None = None) -> str:
    """*origin*'s one-use launch link: a launch ticket (``checked``, for *login_uid* too) for a browser
    launcher, else one the user opens by hand (``mint_printed_launch_ticket``), opening the page at *query*."""
    ticket = mint_launch_ticket(state, login_uid) if checked else mint_printed_launch_ticket(state)
    return launch_link(origin, ticket, query)


def mint_printed_launch_ticket(state) -> str:
    """Ticket for a launch link the user opens by hand where nothing identifies the redeeming
    connection's owner (macOS, the BSDs, WSL): it spends without that check, as a window ticket does, so
    ``hermes webapp`` prints it and never passes it to a browser launcher."""
    return _mint_handoff_ticket(state, LAUNCH_TICKET_TTL_SECONDS, launch=False)


def _peer_is_server_user(request: Request, platform: str = sys.platform) -> bool:
    """Whether a launch ticket that crossed a browser launcher's argv may be spent over this
    request's connection on *platform* (a ``sys.platform`` value, this host's by default).

    Linux checks that the connection belongs to the OS user running the server. Windows checks
    nothing and always says yes: the protection there is that the ticket travels only in the
    launcher's command line, which only its own user, SYSTEM and elevated administrators can read.
    Elsewhere (macOS, the BSDs) every local user can read the launcher's argv and nothing here
    identifies the connection's owner, so an argv-carried launch ticket cannot be redeemed; WSL
    never mints one. Authenticated child-window tickets and the launch tickets ``hermes webapp``
    prints for the user to open by hand (``mint_printed_launch_ticket``) do not use this launcher
    channel.
    """
    if platform == "win32":
        return True
    if platform != "linux":
        return False
    return _peer_uid(request) == os.getuid()  # windows-footgun: ok — Linux-only branch


def _peer_uid(request: Request) -> int | None:
    """The OS user who owns the client end of *request*'s loopback connection, or None (Linux only)."""
    client, server = request.client, request.scope.get("server")
    if client is None or not server:
        return None
    return loopback_peer_uid((client.host, client.port), (server[0], server[1]))


def _may_spend_launch_ticket(request: Request, login_uid: int | None) -> bool:
    """Whether a launch ticket may be spent over *request*'s connection: the server user's, or that of
    *login_uid*, the login that asked for the link (its SSH tunnel carries the browser). Nobody else's."""
    return _peer_is_server_user(request) or (login_uid is not None and _peer_uid(request) == login_uid)


@router.post("/api/webapp/window-ticket")
async def issue_window_ticket(request: Request):
    from hermes_cli.web_server import _require_token

    _require_private_webapp(request)
    _require_token(request)
    ticket = _mint_handoff_ticket(request.app.state, WINDOW_TICKET_TTL_SECONDS, launch=False)
    return JSONResponse({"ticket": ticket}, headers={"Cache-Control": "no-store"})


def _ticket_principal(request: Request) -> tuple[dict, str | None]:
    """``({user_id, provider, issuer}, session_token)`` of the caller: its verified login (no
    token), or on an unauthenticated loopback bind ``SESSION_TOKEN_OWNER`` and the browser session
    token it presented (``None`` for a provisioned ``HERMES_DASHBOARD_SESSION_TOKEN``)."""
    session = getattr(request.state, "session", None)
    if session is not None:
        return {"user_id": session.user_id, "provider": session.provider,
                "issuer": getattr(session, "issuer", "") or ""}, None
    if not getattr(request.app.state, "auth_required", False):
        from hermes_cli import web_server
        from hermes_cli.web_server_boundary import loopback_browser_token
        if web_server._has_valid_session_token(request):
            return dict(SESSION_TOKEN_OWNER), loopback_browser_token(
                request, web_server._SESSION_TOKEN, web_server._SESSION_HEADER_NAME)
    raise HTTPException(status_code=401, detail="Unauthorized")


def mint_socket_ticket(identity: dict, socket: str, *, session_token: str | None = None,
                       sign_in: str | None = None, profile_home: str | None = None,
                       plugin: str | None = None, remote_profile: str | None = None,
                       connection_id: str | None = None, portal_token: str | None = None,
                       login_proof: str | None = None) -> str:
    """A one-use ticket that opens only *socket* (``web_session_sockets.GATEWAY_SOCKET``,
    ``HOST_TERMINAL_SOCKET``, ``PLUGIN_SOCKET``, ``RELAY_SOCKET`` or one of ``AUDIO_SOCKETS``) as
    *identity*. Minted with *session_token*, or by a login whose sign-in binding was checked against
    the browser credential of generation *sign_in* (``hermes_cli.webapp_sign_in``), it records that
    credential's generation (``hermes_cli.browser_credential``): it opens nothing once that
    credential is replaced, and the socket it opens closes when the browser signs out. With
    *profile_home* the socket it opens answers for that profile (``chat_ws.gateway_ws`` /
    ``PluginApiWebSocketGate``). With *plugin* it opens only that plugin's namespace; with
    *connection_id* and *remote_profile* a plugin-scoped relay ticket binds both the saved gateway
    and its remote profile selector. *portal_token* (a relay ticket on a Hermes Cloud machine: the
    viewer's Portal sign-in, ``passes.actor_of``) stays server-side with the ticket, so the relayed
    socket mints its machine pass for that viewer. *login_proof* (a person login's access token,
    Req 21b) also stays server-side with the ticket: the relay re-verifies it at the gateway before
    that gateway signs a forward token for a login subject; a deployment/loopback identity carries
    none."""
    from gateway.login_proof import person_login_provider
    from hermes_cli.browser_credential import generation_of
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket

    extra = {"socket": socket}
    if session_token is not None:
        extra["session_token"] = generation_of(session_token)
    if sign_in is not None:
        extra["sign_in"] = sign_in
    if profile_home is not None:
        extra["profile_home"] = profile_home
    if plugin is not None:
        extra["plugin"] = plugin
    if remote_profile is not None:
        extra["remote_profile"] = remote_profile
    if connection_id is not None:
        extra["connection_id"] = connection_id
    if portal_token:
        extra["portal_token"] = portal_token
    if login_proof and person_login_provider(identity.get("provider")):
        extra["login_proof"] = login_proof
    return mint_ticket(user_id=identity["user_id"], provider=identity["provider"],
                       issuer=identity.get("issuer", ""), extra=extra)


def _login_proof(request: Request, identity: dict) -> str | None:
    """The caller's verified login access token for the ticket's server-side ``login_proof``.

    Only a person login (OIDC/basic) carries one: the relay re-verifies it at the gateway before
    a forward token is signed for its login subject; a deployment/loopback session carries none.
    """
    from gateway.login_proof import person_login_provider

    session = getattr(request.state, "session", None)
    proof = getattr(session, "access_token", "") if session is not None else ""
    if isinstance(proof, str) and proof and person_login_provider(identity.get("provider")):
        return proof
    return None


def _relay_portal_token(request: Request, socket: str) -> str | None:
    """The viewer's Portal sign-in a relay ticket keeps (``passes.actor_of``); None for any other
    socket, or off a Hermes Cloud machine."""
    from hermes_cli.cloud_agents.passes import actor_of

    return (actor_of(getattr(request.state, "session", None)) or None) if socket == RELAY_SOCKET else None


def _socket_ticket_response(request: Request, identity: dict, socket: str, session_token: str | None,
                            profile_home: str | None = None, plugin: str | None = None,
                            remote_profile: str | None = None,
                            connection_id: str | None = None) -> JSONResponse:
    from hermes_cli.dashboard_auth.ws_tickets import TTL_SECONDS
    from hermes_cli.webapp_sign_in import sign_in_of

    ticket = mint_socket_ticket(identity, socket, session_token=session_token, sign_in=sign_in_of(request),
                                profile_home=profile_home, plugin=plugin, remote_profile=remote_profile,
                                connection_id=connection_id, portal_token=_relay_portal_token(request, socket),
                                login_proof=_login_proof(request, identity))
    payload: dict[str, object] = {"ticket": ticket, "ttl_seconds": TTL_SECONDS}
    if plugin is not None:
        payload["plugin"] = plugin
    if connection_id is not None:
        payload["connection_id"] = connection_id
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


#: Every socket a Webapp page dials with a one-use ticket from ``POST /api/webapp/socket-ticket``, by
#: its ``web_session_sockets`` name: the ``web_server_surface.SurfacePolicy`` field that lets a surface
#: mint it, and whether the mint checks the profile the page will dial (400/404), so a stale tab learns
#: its profile is gone there rather than from a socket that keeps closing.
SOCKET_TICKETS: dict[str, tuple[str, bool]] = {
    GATEWAY_SOCKET: ("gateway_ticket", True),
    HOST_TERMINAL_SOCKET: ("host_terminal", False),
    SPEAK_STREAM_SOCKET: ("gateway_ticket", False),
    TRANSCRIBE_STREAM_SOCKET: ("gateway_ticket", False),
    RELAY_SOCKET: ("gateway_connections", False),
    PLUGIN_SOCKET: ("gateway_ticket", True),
}

async def _read_bounded_body(request: Request, limit: int) -> bytes:
    """Read *request*'s body up to *limit* bytes, answering 413 before buffering past it."""
    too_large = f"Request body exceeds {limit} bytes"
    for raw_length in request.headers.getlist("content-length"):
        try:
            declared = int(raw_length)
        except ValueError as exc:
            raise HTTPException(400, "Invalid Content-Length") from exc
        if declared < 0:
            raise HTTPException(400, "Invalid Content-Length")
        if declared > limit:
            raise HTTPException(413, too_large)
    body = bytearray()
    async for part in request.stream():
        if len(body) + len(part) > limit:
            raise HTTPException(413, too_large)
        body.extend(part)
    return bytes(body)


@router.post("/api/webapp/experiments/evaluate")
async def evaluate_experiments(request: Request) -> JSONResponse:
    """Use the local login only on an authenticated native request, never a browser's."""
    from hermes_cli import experiments, webapp_sign_in
    from hermes_cli.auth_constants import DEFAULT_NOUS_PORTAL_URL

    native = getattr(request.state, "native_http_principal", None) is not None
    if not native and not (webapp_sign_in.applies(request) and webapp_sign_in.sign_in_of(request)):
        raise HTTPException(404, "Not Found")
    raw = await _read_bounded_body(request, 2048)
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "Invalid JSON") from exc
    keys = body.get("experiments") if isinstance(body, dict) and len(body) == 1 else None
    if not experiments.valid_experiments(keys):
        raise HTTPException(400, "Invalid experiments")

    if native:
        variants = await experiments.evaluate_experiments(keys, surface="desktop")
    else:
        session = request.state.session
        token = session.access_token if session.provider == "nous" and session.issuer == DEFAULT_NOUS_PORTAL_URL else None
        variants = await experiments.evaluate_experiments(keys, surface="webapp", viewer_token=token)
    return JSONResponse({"variants": variants}, headers={"Cache-Control": "no-store"})


async def _batch_socket_names(request: Request, socket: str) -> list[str] | None:
    """The sockets one POST asks for, in order — None for the body-less single-ticket query form."""
    raw = await _read_bounded_body(request, MAX_BATCH_TICKET_BODY_BYTES)
    try:
        return parse_socket_ticket_batch(raw, socket)
    except BatchTicketParseError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


def _check_socket_surface(request: Request, socket: str) -> bool:
    """400 for a socket no ticket opens, 404 when this surface mints none; whether it checks a profile."""
    if socket not in SOCKET_TICKETS:
        raise HTTPException(400, "Unknown socket")
    surface, checks_profile = SOCKET_TICKETS[socket]
    if not getattr(policy(request.app.state), surface):
        raise HTTPException(404, f"Webapp {socket} tickets are unavailable on this surface")
    return checks_profile


def _ticket_scope(socket: str, checks_profile: bool, profile: str | None, plugin: str | None,
                  connection_id: str | None) -> dict:
    """What one *socket* ticket is bound to (``mint_socket_ticket``'s scope keywords), validated:
    400/404 for a plugin, connection or profile the ticket cannot answer for."""
    from hermes_cli.config import get_process_hermes_home
    from hermes_cli.web_server_cron import _cron_profile_home
    from hermes_cli.web_server_profiles import _is_current_profile

    validated_plugin: str | None = None
    if socket == PLUGIN_SOCKET or (socket == RELAY_SOCKET and plugin is not None):
        validated_plugin = validate_plugin_id(plugin)
        if validated_plugin is None:
            raise HTTPException(400, "Invalid plugin id")
    elif plugin is not None:
        raise HTTPException(400, "Plugin scope is only valid for plugin and relay tickets")
    profile_home = None
    remote_profile: str | None = None
    validated_connection: str | None = None
    if checks_profile:
        if connection_id is not None:
            raise HTTPException(400, "Connection scope is only valid for relayed plugin tickets")
        if socket == PLUGIN_SOCKET:
            if profile is not None and not _is_current_profile(profile):
                _name, home = _cron_profile_home(profile)
                profile_home = str(home.resolve())
            else:
                profile_home = str(get_process_hermes_home().resolve())
        else:
            _name, home = _cron_profile_home(profile)
            if socket == GATEWAY_SOCKET and profile:
                profile_home = str(home)
    elif socket == RELAY_SOCKET and validated_plugin is not None:
        from hermes_cli.profiles import normalize_profile_name, validate_profile_name

        trimmed_conn = (connection_id or "").strip()
        if not trimmed_conn or trimmed_conn == "local" or len(trimmed_conn) > 128 or any(c in "/\\?#" for c in trimmed_conn):
            raise HTTPException(400, "Invalid connection id")
        validated_connection = trimmed_conn
        raw_profile = (profile or "").strip()
        if raw_profile:
            normalized_profile = normalize_profile_name(raw_profile)
            try:
                validate_profile_name(normalized_profile)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            remote_profile = normalized_profile
        else:
            remote_profile = ""
    elif connection_id is not None:
        raise HTTPException(400, "Connection scope is only valid for relayed plugin tickets")
    return {"profile_home": profile_home, "plugin": validated_plugin, "remote_profile": remote_profile,
            "connection_id": validated_connection}


@router.post("/api/webapp/socket-ticket")
async def issue_socket_ticket(request: Request, socket: str = "", profile: str | None = None,
                              plugin: str | None = None, connection_id: str | None = None):
    """The browser's one-use ticket for one dial of *socket* on this same origin: ``gateway`` for
    ``/api/ws`` (also offered as the ``hermes-gateway-ticket.`` subprotocol), ``host-terminal`` for
    ``/api/host-terminal``, ``speak-stream`` and ``transcribe-stream`` for ``/api/audio/<name>``,
    ``relay`` for ``/api/relay/<id>/...``, and ``plugin`` for ``/api/plugins/<plugin>/...`` (offered
    only as the ``hermes-plugin-ticket.`` subprotocol). The upgrade gate redeems it as this caller's
    login; it opens that socket and nothing else, so the browser mints one per dial. A ``gateway``
    or ``plugin`` ticket minted with *profile* binds it so the socket answers for *profile*, never
    for the gateway's launch profile.

    A reconnect burst can mint all of its tickets in ONE request: post ``{"sockets": [name, ...]}``
    or ``{"socket": name, "count": n}`` and read ``{"tickets": [{socket, ticket, ttl_seconds}, ...]}``
    back in the order asked. Every ticket keeps every property of the single form — single use, 30 s
    TTL, this caller's identity, this surface's policy, its own audit line at redemption — because
    the batch changes the round trip, not the grant. A batch carries no *plugin* or *connection_id*
    scope (400): those bind one plugin and one saved connection per ticket. A body-less request keeps
    the original single-ticket answer.
    """
    names = await _batch_socket_names(request, socket)
    if names is None:
        checks_profile = _check_socket_surface(request, socket)
        identity, session_token = _ticket_principal(request)
        scope = _ticket_scope(socket, checks_profile, profile, plugin, connection_id)
        return _socket_ticket_response(request, identity, socket, session_token, **scope)
    if plugin is not None or connection_id is not None:
        raise HTTPException(400, "Plugin and connection scopes are minted one ticket per request")
    checks = {name: _check_socket_surface(request, name) for name in names}
    identity, session_token = _ticket_principal(request)
    # Every name is validated before the first ticket exists: a refused batch mints nothing.
    scopes = {name: _ticket_scope(name, checks[name], profile, None, None) for name in checks}
    return _batch_ticket_response(request, identity, session_token, names, scopes)


def _batch_ticket_response(request: Request, identity: dict, session_token: str | None, names: list[str],
                           scopes: dict[str, dict]) -> JSONResponse:
    """One ``mint_socket_ticket`` per named socket, in order: batching is the round trip, never the
    credential — each is the same single-use ticket the single form mints, with its own grant."""
    from hermes_cli.dashboard_auth.ws_tickets import TTL_SECONDS
    from hermes_cli.webapp_sign_in import sign_in_of

    sign_in = sign_in_of(request)
    login_proof = _login_proof(request, identity)
    tickets = [{"socket": name, "ticket": mint_socket_ticket(identity, name, session_token=session_token,
                                                              sign_in=sign_in, portal_token=_relay_portal_token(request, name),
                                                              login_proof=login_proof,
                                                              **scopes[name]),
                "ttl_seconds": TTL_SECONDS} for name in names]
    return JSONResponse({"tickets": tickets, "ttl_seconds": TTL_SECONDS}, headers={"Cache-Control": "no-store"})


@router.post("/webapp/window-session")
async def redeem_window_ticket(request: Request):
    from hermes_cli import browser_credential

    _require_private_webapp(request)
    # This endpoint deliberately sits outside /api: the child window or launch
    # tab has no session yet. Only a purpose-specific ticket can exchange for
    # the existing one.
    # Private links use the actual bind origin, which may differ from a
    # configured loopback public_url. Host validation remains in middleware;
    # proxy-normalized ASGI scheme/Host (not raw forwarded headers) are trusted.
    origins = request.headers.getlist("origin")
    origin = _http_origin(origins[0]) if len(origins) == 1 else None
    target_origin = _http_origin(f"{request.url.scheme}://{request.url.netloc}")
    if origin is None or origin != target_origin:
        raise HTTPException(403, "Webapp window handoff requires a same-origin request")
    # Keep the unauthenticated exchange body-free; never parse an arbitrary
    # JSON/multipart payload just to extract a fixed-size capability.
    ticket = request.headers.get("X-Hermes-Window-Ticket", "")
    with _ticket_lock:
        tickets = getattr(request.app.state, "webapp_window_tickets", {})
        entry = tickets.get(ticket)
        if entry is not None and entry[0] <= time.monotonic():
            entry = None
        # A launch ticket crossed a browser launcher's argv: only a connection owned by this
        # server's user, or by the login that asked for the link, may spend it, and a refused
        # attempt must not burn it for the real browser. The answer says so, for the launch page.
        if entry is not None and entry[2] and not _may_spend_launch_ticket(request, entry[3]):
            return JSONResponse({"detail": "This connection belongs to another user of this computer",
                                 "reason": "other_user"}, status_code=403, headers={"Cache-Control": "no-store"})
        if entry is not None:
            del tickets[ticket]
    token = browser_credential.current_if(entry[1]) if entry is not None else None
    if token is None:
        raise HTTPException(403, "Webapp window link expired or was already used; open a new window")
    return JSONResponse({"token": token}, headers={"Cache-Control": "no-store"})


# The credential goes to this tab's sessionStorage, where the Webapp reads it at boot
# (browser-launch-session.ts), never into a URL: the browser keeps every address it opens in its history.
_LAUNCH_SCRIPT = r"""
const basePath = __BASE_PATH__;
const params = new URLSearchParams(location.hash.slice(1));
history.replaceState(null, '', location.pathname);
const ticket = params.get('ticket') || '';
const show = message => { document.getElementById('status').textContent = message; };
const fail = () => show('This launch link was already used or has expired. Run __COMMAND__ again for a new one.');
const refused = async response => {
  const {reason} = await response.json().catch(() => ({}));
  if (reason !== 'other_user') { fail(); return; }
  show('Hermes did not open this link because this browser\'s connection does not belong to the user that runs Hermes. '
    + 'If you use an SSH tunnel, sign in to SSH as that user to open it, then run __COMMAND__ again for a new link.');
};
if (!/^[A-Za-z0-9_-]{43}$/.test(ticket)) {
  fail();
} else {
  fetch(`${basePath}/webapp/window-session`, {
    method: 'POST', credentials: 'same-origin', headers: {'X-Hermes-Window-Ticket': ticket}
  }).then(async response => {
    if (!response.ok) { await refused(response); return; }
    const {token} = await response.json();
    // Any value the backend accepts: a provisioned token (HERMES_DASHBOARD_SESSION_TOKEN) has no fixed form.
    if (typeof token !== 'string' || !token) throw new Error();
    try {
      sessionStorage.setItem(`hermes.webapp.session.v1:${JSON.stringify([location.origin, basePath])}`, token);
    } catch {
      show('This browser does not let Hermes keep its sign-in in this tab. Allow site data for this '
        + 'address, then run __COMMAND__ again.');
      return;
    }
    const target = new URL(`${basePath}/`, location.origin);
    target.search = params.get('query') || '';
    location.replace(target.href);
  }).catch(() => show('This page could not reach Hermes. Check that Hermes is running, and your SSH tunnel if you use '
    + 'one, then run __COMMAND__ again.'));
}
"""


def _handoff_page(request: Request, title: str, status: str, script: str) -> HTMLResponse:
    """Credential-free, uncached page whose only script is *script* (``__BASE_PATH__`` bound)."""
    from hermes_cli.web_server_dashboard import _normalise_prefix

    prefix = _normalise_prefix(request.headers.get("x-forwarded-prefix"))
    nonce = secrets.token_urlsafe(16)
    script = script.replace("__BASE_PATH__", json.dumps(prefix).replace("</", "<\\/"))
    return HTMLResponse(
        '<!doctype html><meta charset="utf-8"><meta name="referrer" content="no-referrer">'
        f'<title>{title}</title><p id="status">{status}</p>'
        f'<script nonce="{nonce}">{script}</script>',
        headers={
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{nonce}'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        },
    )


@router.get("/webapp/launch")
async def launch_page(request: Request):
    """Where the server's own browser-open lands: spends the one-use launch ticket from the
    fragment (never sent to the server), keeps the credential it receives in this tab's
    sessionStorage and enters the Webapp at an address that carries neither."""
    from hermes_cli.web_server_surface import surface

    _require_private_webapp(request)
    command = "hermes webapp" if surface(request.app.state) == "webapp" else "hermes dashboard"
    return _handoff_page(request, "Opening Hermes", "Opening Hermes…", _LAUNCH_SCRIPT.replace("__COMMAND__", command))


# No credential appears in this public page or in its URL. The fragment
# names a transient channel; the authorized parent mints a one-use ticket.
_WINDOW_SCRIPT = r"""
const basePath = __BASE_PATH__;
const params = new URLSearchParams(location.hash.slice(1));
history.replaceState(null, '', location.pathname);
const id = params.get('channel') || '';
const status = document.getElementById('status');
if (!/^[a-f0-9-]{36}$/.test(id)) {
  status.textContent = 'Open this window from an authorized Hermes Webapp tab.';
} else {
  const channel = new BroadcastChannel(`hermes.webapp.window:${id}`);
  let receiving = false;
  let finished = false;
  const controller = new AbortController();
  const fail = message => {
    if (finished) return;
    finished = true;
    controller.abort();
    status.textContent = message;
    channel.postMessage({type: 'error'});
    channel.close();
    clearTimeout(timeout);
  };
  const timeout = setTimeout(() => fail('This window link expired. Open a new window from the original tab.'), 30000);
  channel.onmessage = async event => {
    if (receiving) return;
    if (event.data?.error) { fail(event.data.error); return; }
    const ticket = event.data?.ticket;
    if (typeof ticket !== 'string' || !/^[A-Za-z0-9_-]{43}$/.test(ticket)) return;
    receiving = true;
    try {
      const response = await fetch(`${basePath}/webapp/window-session`, {
        method: 'POST', credentials: 'same-origin',
        headers: {'X-Hermes-Window-Ticket': ticket}, signal: controller.signal
      });
      if (!response.ok) throw new Error('Window authorization expired. Open a new window from the original tab.');
      const {token} = await response.json();
      if (finished) return;
      if (typeof token !== 'string' || !token) throw new Error('Invalid window authorization.');
      sessionStorage.setItem(`hermes.webapp.session.v1:${JSON.stringify([location.origin, basePath])}`, token);
      const target = new URL(`${basePath}/`, location.origin);
      target.search = params.get('query') || '';
      target.hash = params.get('route') || '/';
      channel.postMessage({type: 'done'});
      finished = true;
      clearTimeout(timeout);
      channel.close();
      location.replace(target.href);
    } catch (error) { fail(error.message || 'Could not authorize this window. Open it again from the original tab.'); }
  };
  channel.postMessage({type: 'ready'});
}
"""


@router.get("/webapp/window")
async def child_window_page(request: Request):
    _require_private_webapp(request)
    return _handoff_page(request, "Opening Hermes", "Authorizing this Hermes window…", _WINDOW_SCRIPT)
