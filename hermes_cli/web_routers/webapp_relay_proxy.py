"""The Webapp's forwarding proxy: ``/api/relay/<connection id>/<path>`` carries a signed-in browser's
REST calls and sockets to a gateway saved in this machine's connection list
(``hermes_cli.gateway_connections``), keyed by the same registry id native Desktop uses.

HTTP. The browser's request is sent on as ``<connection url>/<path>`` with the credential saved for
that connection, the way Desktop sends it (``hermes_cli.webapp_relay_target``), body and response
streamed both ways. Cookies, the browser's own credentials and forwarding headers never cross. Only
headers that describe the body come back, under a sandboxing content policy, and a redirect only
within the gateway: what it serves never acts on this gateway's origin. A 401 from the gateway means
the saved credential no longer works there, so the browser gets a 409 ``relay_reconnect`` instead of
being sent to this gateway's sign-in. A Hermes Cloud row whose machine pass the portal refuses to
this install's Nous login (a login without the Cloud scope) answers 409 ``cloud_signin_required``:
only a new Nous sign-in here helps, and the browser offers it.

Sockets. A relayed socket opens only with this gateway's one-use ``relay`` ticket (``?relay_ticket=``,
minted by ``POST /api/webapp/socket-ticket?socket=relay``) for the same identity, and is tracked with
the browser's other sockets, so signing out here closes it. The socket's credential at the other
gateway is minted here per dial (its session token, or a one-use ticket). Frames pass through as they
are; each side's close reaches the other, and removing the connection closes it.
"""
from __future__ import annotations

import asyncio
import contextlib
import http.cookiejar
import logging
import threading
import urllib.parse
import weakref
from typing import Optional

import httpx
from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import AnyHttpUrl
from starlette.background import BackgroundTask

from hermes_cli import webapp_relay_target as reach
from hermes_cli.gateway_connections_ssh_transport import WINDOWS_MUX_REQUIRED
from hermes_cli.web_server_session_relay import _reason_text

_log = logging.getLogger(__name__)
router = APIRouter()

_PREFIX = "/api/relay/"
_TRANSFER_PIN = "x-hermes-transfer-url"
_HOP_BY_HOP = frozenset({"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
                         "trailer", "transfer-encoding", "upgrade"})
#: Request headers that never cross to the other gateway: this one's credentials and the browser's
#: provenance. The saved connection's credential replaces them.
_DROP_REQUEST = _HOP_BY_HOP | frozenset({
    _TRANSFER_PIN, "host", "cookie", "authorization", "origin", "referer", "x-hermes-session-token", "forwarded",
    "x-real-ip", "x-hermes-gateway-ticket", "x-hermes-window-ticket", "x-hermes-background"})
#: Response headers that cross back from the gateway: what describes the body. Anything else would
#: let the gateway act on this one's origin (cookies, CORS, HSTS, service workers, site-data
#: clearing, refreshes, its own content policy, or caching that outlives the grant).
_KEEP_RESPONSE = frozenset({
    "content-type", "content-length", "content-encoding", "content-language", "content-disposition",
    "content-range", "accept-ranges", "vary", "retry-after"})
#: Whatever the gateway sends is its content, not this gateway's page: a document opened from it runs in
#: an opaque origin with no scripts, nothing is sniffed into one, and the browser keeps no copy for
#: after a revoke or for another account signed in here later.
_RESPONSE_POLICY = {"Content-Security-Policy": "sandbox", "X-Content-Type-Options": "nosniff",
                    "Cache-Control": "no-store"}
_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
#: The most a relayed frame may carry: what the gateway's own socket accepts (file.attach data URLs).
_MAX_FRAME = 384 * 1024 * 1024
#: What a URL parser reads as the "." and ".." path segments (WHATWG URL, any letter case).
_DOT = frozenset({".", "%2e"})
_DOT_DOT = frozenset({"..", ".%2e", "%2e.", "%2e%2e"})
#: Credentials the browser may put on a relayed socket's query: this gateway's ticket, and any the
#: page carried for a direct dial. The other gateway's credential is minted here instead.
_CREDENTIAL_QUERY = frozenset({"relay_ticket", "ticket", "token"})


# ---- Shared client ----------------------------------------------------------------------------

def relay_client(state):
    """This listener's HTTP client for relayed requests, one per event loop: no redirects followed,
    no proxy settings from the environment, no read deadline (streams run as long as they run), and
    no cookies kept: every request carries its connection's saved credential, and a cookie is not
    scoped to a port, so one set by any gateway (or a proxy in front of it) would reach the others."""
    loop = asyncio.get_running_loop()
    held = getattr(state, "webapp_relay_client", None)
    if held is not None and held[0] is loop:
        return held[1]
    no_cookies = http.cookiejar.CookieJar(policy=http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))
    client = httpx.AsyncClient(follow_redirects=False, trust_env=False, cookies=no_cookies,
                               timeout=httpx.Timeout(connect=15.0, read=None, write=60.0, pool=15.0))
    state.webapp_relay_client = (loop, client)
    return client


# ---- Routing ----------------------------------------------------------------------------------

def _available(state) -> bool:
    """Saved connections are reached from the Webapp only (the surface that serves their list)."""
    from hermes_cli.web_server_surface import policy
    return policy(state).gateway_connections


#: Marks a request no user asked for (the Webapp's roster, keeper and sync reads): a sleeping Hermes
#: Cloud machine is not woken for it. Every other request goes through and wakes the machine.
BACKGROUND_HEADER = "x-hermes-background"


def _background(request: Request) -> bool:
    return request.headers.get(BACKGROUND_HEADER) == "1"


async def _resolve(state, connection_id: str, rejected: Optional[reach.Target] = None,
                   background: bool = False, actor_token: str = "") -> Optional[reach.Target]:
    """*actor_token*: the viewer a Hermes Cloud machine's pass is minted for (``passes.actor_of``):
    the request's own sign-in, or the one its socket ticket recorded."""
    if not _available(state):
        return None
    return await reach.resolve_target(connection_id, rejected=rejected, background=background,
                                      actor_token=actor_token)


def _actor(request: Request) -> str:
    from hermes_cli.cloud_agents.passes import actor_of

    return actor_of(getattr(request.state, "session", None))


def _target(scope, gateway_id: str, *, drop_query: frozenset[str] = frozenset()) -> Optional[str]:
    """The raw path and query a relayed request names on the gateway, or None when it is not one
    this relay carries (malformed, or another relay: one hop)."""
    raw = (scope.get("raw_path") or scope.get("path", "").encode("utf-8")).decode("latin-1")
    lead = f"{_PREFIX}{gateway_id}"
    index = raw.find(lead)
    if index < 0:
        return None
    rest = raw[index + len(lead):] or "/"
    # Judge the path the way it may be read after this check: the HTTP client resolves dot segments and
    # drops a fragment before it sends, and a proxy in front of the gateway may decode the path before it
    # routes. "/x/../api/relay/..." would name another relay, "/..%2Fy" a path above the connection's
    # base URL. The path itself goes on as it came: an ID may carry an encoded slash.
    seen = urllib.parse.unquote(rest).replace("\\", "/")
    if (not rest.startswith("/") or "#" in rest or seen.startswith(("//", _PREFIX))
            or not {".", ".."}.isdisjoint(seen.split("/"))):
        return None
    query = (scope.get("query_string") or b"").decode("latin-1")
    if drop_query and query:
        pairs = [part for part in query.split("&")
                 if urllib.parse.unquote_plus(part.split("=", 1)[0]) not in drop_query]
        query = "&".join(pairs)
    return f"{rest}?{query}" if query else rest


def _signed_in(request: Request) -> None:
    """Behind the sign-in gate, a login; on a loopback Webapp the session-token check already ran
    (``web_server`` refuses an ``/api/`` request without it). Only the Webapp's own page relays: the
    session cookie is ``SameSite=Lax``, so another site's top-level navigation would otherwise make a
    GET here with the saved credential. A client without Fetch Metadata is not judged."""
    if getattr(request.app.state, "auth_required", False) and getattr(request.state, "session", None) is None:
        raise HTTPException(401, "Unauthorized")
    if any(value.strip().lower() != "same-origin" for value in request.headers.getlist("sec-fetch-site")):
        raise HTTPException(403, "Relayed requests must come from this Webapp's own page.")


def _without_dot_segments(path: str) -> str:
    """Absolute *path* with its "." and ".." segments resolved the way a browser resolves them."""
    segments, kept = path.split("/")[1:], []
    for index, segment in enumerate(segments):
        lowered = segment.lower()
        if lowered in _DOT_DOT:
            if kept:
                kept.pop()
        elif lowered not in _DOT:
            kept.append(segment)
            continue
        if index == len(segments) - 1:
            kept.append("")  # a trailing "." or ".." leaves a directory path
    return "/" + "/".join(kept)


def _relayed_location(value: str, gateway_url: str, base: str) -> Optional[str]:
    """Where a gateway's redirect points, under this relay; None when it leaves the gateway.

    The browser resolves the Location against this gateway, so its dot segments are resolved here first,
    against the other gateway: ``/../api/gateway/restart`` names its route, never this one's.
    A browser drops tabs and newlines from a URL and reads a backslash as a slash, so a Location
    with those (or any whitespace or control character) is refused rather than reparsed."""
    if value.startswith(f"{gateway_url}/") or value == gateway_url:
        value = value[len(gateway_url):] or "/"
    if (not value.startswith("/") or value.startswith("//") or "\\" in value
            or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)):
        return None
    end = min((i for i in (value.find("?"), value.find("#")) if i >= 0), default=len(value))
    return f"{base}{_without_dot_segments(value[:end])}{value[end:]}"


class _TransferTargetChanged(Exception):
    """The saved route no longer names the gateway confirmed by the user."""


def _transfer_base(value: str) -> str:
    """Use Pydantic's WHATWG URL parser, matching Desktop's transferDestination."""
    try:
        url = AnyHttpUrl(value)
    except ValueError as exc:
        raise _TransferTargetChanged from exc
    path = url.path or ""
    authority = str(url).partition("#")[0].partition("?")[0].removesuffix(path)
    # Desktop's URL parser escapes a literal caret in a path; Pydantic leaves it alone.
    return authority + (path.rstrip("/").replace("^", "%5E") or "/")


async def _send(request: Request, row: reach.Target, method: str, target: str, headers: dict[str, str],
                has_body: bool) -> tuple[reach.Target, httpx.Response]:
    """Send the request to *row*; a sign-in the remote answers 401 to earns one forced refresh and
    one resend (Desktop's ``oauth-rest-request.ts`` rule), when the request has no body to replay."""
    client = relay_client(request.app.state)

    async def once(to: reach.Target) -> httpx.Response:
        # A pin can only refuse a send, never select a route, including after a credential refresh.
        pins = request.headers.getlist(_TRANSFER_PIN)
        base = to.base_url
        if pins:
            # HTTPX parses some raw saved addresses differently. Dispatch exactly what we checked.
            checked = _transfer_base(base)
            if len(pins) != 1 or _transfer_base(pins[0]) != checked:
                raise _TransferTargetChanged
            base = checked.rstrip("/")
        try:
            upstream = client.build_request(method, f"{base}{target}", headers={**headers, **to.headers},
                                            content=request.stream() if has_body else None)
        except (httpx.InvalidURL, ValueError) as exc:
            if pins:
                raise _TransferTargetChanged from exc
            raise
        return await client.send(upstream, stream=True)

    response = await once(row)
    if response.status_code != 401 or not row.bearer or has_body:
        return row, response
    await response.aclose()
    rotated = await _resolve(request.app.state, row.connection_id, rejected=row, background=_background(request),
                             actor_token=row.actor_token)
    if rotated is None or rotated.bearer == row.bearer:
        return row, await once(row)
    return rotated, await once(rotated)


#: Names THIS relay's own refusal (its ``error`` code) on the answer. A relayed machine's response keeps
#: only ``_KEEP_RESPONSE`` headers, so a machine can send the same 409 body but never this mark: the
#: browser trusts a refusal (``cloud_signin_required`` and the sign-in prompt) only when it is set.
RELAY_REFUSAL_HEADER = "X-Hermes-Relay-Refusal"

# Resolution errors can include transport diagnostics. Only send browser-facing guidance.
_SIGN_IN_DETAIL = "Sign in to Nous again to access this machine."
_RECONNECT_DETAIL = "Could not connect to this gateway. Check Settings → Gateways."


def _reconnect_detail(exc: reach.Unreachable) -> str:
    # Preserve the actionable Windows refusal without returning arbitrary SSH errors.
    return WINDOWS_MUX_REQUIRED if str(exc) == WINDOWS_MUX_REQUIRED else _RECONNECT_DETAIL


def _refusal(error: str, connection_id: str, detail: str, status: int, **extra: str) -> JSONResponse:
    return JSONResponse({"error": error, "connection_id": connection_id, "detail": detail, **extra},
                        status_code=status, headers={RELAY_REFUSAL_HEADER: error})


@router.api_route(_PREFIX + "{connection_id}/{path:path}", methods=_METHODS)
async def relay_http(request: Request, connection_id: str, path: str):
    from hermes_cli.dashboard_auth.prefix import prefix_from_request

    state = request.app.state
    _signed_in(request)
    try:
        row = await _resolve(state, connection_id, background=_background(request), actor_token=_actor(request))
    except reach.Asleep:
        return _refusal("machine_asleep", connection_id, "Open this machine to wake it.", 409)
    except reach.SignInRequired as exc:
        return _refusal("cloud_signin_required", connection_id, _SIGN_IN_DETAIL, 409, reason=exc.reason)
    except reach.Unreachable as exc:
        return _refusal("relay_reconnect", connection_id, _reconnect_detail(exc), 409)
    if row is None:
        raise HTTPException(404, "No such connection")
    target = _target(request.scope, connection_id)
    if target is None:
        raise HTTPException(400, "Not a route this relay carries")
    method = request.method.upper()
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in _DROP_REQUEST and not k.lower().startswith("x-forwarded-")}
    has_body = method not in {"GET", "HEAD", "OPTIONS"} or request.headers.get("content-length") not in (None, "0")
    try:
        sent = await _send(request, row, method, target, headers, has_body)
    except _TransferTargetChanged:
        return _refusal("transfer_target_changed", connection_id, "Transfer gateway changed.", 409)
    except reach.SignInRequired as exc:
        return _refusal("cloud_signin_required", connection_id, _SIGN_IN_DETAIL, 409, reason=exc.reason)
    except reach.Unreachable as exc:
        return _refusal("relay_reconnect", connection_id, _reconnect_detail(exc), 409)
    except httpx.HTTPError as exc:  # transport failure: the gateway is unreachable from here
        _log.info("Gateway relay to %s failed: %s", row.base_url, exc)
        return _refusal("relay_unreachable", connection_id, f"{row.label} is not reachable from this gateway.", 502)
    row, response = sent
    if response.status_code == 401:
        await response.aclose()
        return _refusal("relay_reconnect", connection_id, f"{row.label} no longer accepts the saved credential. "
                        "Update it in Settings → Gateways.", 409)
    base = f"{prefix_from_request(request)}{_PREFIX}{connection_id}"
    out = {key: value for key, value in response.headers.items() if key.lower() in _KEEP_RESPONSE}
    if "location" in response.headers:
        location = _relayed_location(response.headers["location"], row.base_url, base)
        if location is None:
            await response.aclose()
            return _refusal("relay_redirect", connection_id, f"{row.label} redirected outside itself.", 502)
        out["Location"] = location
    out.update(_RESPONSE_POLICY)
    return StreamingResponse(response.aiter_raw(), status_code=response.status_code, headers=out,
                             background=BackgroundTask(response.aclose))


# ---- Sockets ----------------------------------------------------------------------------------

_live_lock = threading.Lock()
_live: dict[int, tuple[weakref.ref, asyncio.AbstractEventLoop, str]] = {}


def close_gateway_sockets(gateway_id: str) -> int:
    """Close every relayed socket to connection *gateway_id* (it was removed or re-pointed); returns
    how many. Called by the saved-connections routes on remove and on an edit that moves the dial."""
    with _live_lock:
        live = [(key, entry) for key, entry in _live.items() if entry[2] == gateway_id]
        for key, _entry in live:
            del _live[key]
    count = 0
    for _key, (ref, loop, _gid) in live:
        ws = ref()
        if ws is not None and not loop.is_closed():
            asyncio.run_coroutine_threadsafe(_close(ws, 4404, "Gateway removed"), loop)
            count += 1
    return count


async def _close(ws: WebSocket, code: int, reason: str = "") -> None:
    from starlette.websockets import WebSocketDisconnect
    with contextlib.suppress(RuntimeError, OSError, WebSocketDisconnect):
        await ws.close(code=code, reason=_reason_text(reason))


def _sendable(code: Optional[int]) -> int:
    """A close code one side may send for the other's (RFC 6455 §7.4.1 / websockets)."""
    if code is None:
        return 1011
    if 1000 <= code <= 1003 or 1007 <= code <= 1014 or 3000 <= code <= 4999:
        return code
    return 1011


def _relay_plugin_name(path: str, raw_target: Optional[str] = None) -> str:
    """``<name>`` when relayed *path* (and optional *raw_target* before dot normalization) stays
    strictly inside ``/api/plugins/<name>/...``, else ``""``."""
    from hermes_cli.web_session_sockets import validate_plugin_id

    normalized = _without_dot_segments("/" + path.lstrip("/"))
    parts = normalized.split("/")
    if len(parts) < 4 or parts[1] != "api" or parts[2] != "plugins":
        return ""
    name = validate_plugin_id(parts[3])
    if not name or "\\" in path:
        return ""
    if raw_target is not None:
        raw_path = raw_target.split("?", 1)[0]
        if "\\" in raw_path:
            return ""
        raw_norm = _without_dot_segments(raw_path)
        if not raw_norm.startswith(f"/api/plugins/{name}/"):
            return ""
        for segment in raw_path.split("/"):
            decoded = urllib.parse.unquote(segment)
            if decoded in {".", ".."} or "/" in decoded or "\\" in decoded:
                return ""
    return name


def _relay_plugin_profile_matches(ws: WebSocket, bound_profile: str) -> bool:
    """True when *ws*'s ``?profile=`` query params agree with *bound_profile* from the redeemed
    plugin relay ticket."""
    from hermes_cli.profiles import normalize_profile_name

    raw_profiles = [v.strip() for v in ws.query_params.getlist("profile")]
    if bound_profile:
        return bool(raw_profiles) and all(v and normalize_profile_name(v) == bound_profile for v in raw_profiles)
    return not any(raw_profiles)


def _admit_browser(
    ws: WebSocket,
    connection_id: str = "",
    path: str = "",
    raw_target: Optional[str] = None,
) -> tuple[Optional[str], bool, str]:
    """``(browser_credential_generation, used_plugin_subprotocol, bound_remote_profile)`` for a
    relayed socket, or ``(None, False, "")`` on refusal. Relayed plugin WebSockets authenticate
    only via a plugin-, connection-, and profile-scoped ``relay`` ticket carried in
    ``Sec-WebSocket-Protocol: hermes-plugin-v1, hermes-plugin-ticket.<t>``; non-plugin relayed
    sockets reject plugin-scoped tickets."""
    from hermes_cli.dashboard_auth.ws_tickets import TicketInvalid, consume_ticket
    from hermes_cli.web_server_boundary import _plugin_ws_ticket_from_subprotocol, ws_host_origin_reason
    from hermes_cli.web_session_sockets import RELAY_SOCKET, admitted_with, ticket_refusal

    state = ws.app.state
    if not ws.headers.get("origin") or ws_host_origin_reason(ws, state) is not None:
        return None, False, ""
    proto_ticket, proto_reason = _plugin_ws_ticket_from_subprotocol(ws)
    plugin_name = _relay_plugin_name(path, raw_target)
    is_plugin_path = _without_dot_segments("/" + path.lstrip("/")).startswith("/api/plugins/") or (
        raw_target is not None and _without_dot_segments(raw_target.split("?", 1)[0]).startswith("/api/plugins/")
    )
    if proto_reason == "invalid":
        return None, False, ""
    if proto_reason == "ok":
        if not plugin_name or any(k in ws.query_params for k in _CREDENTIAL_QUERY):
            return None, False, ""
        raw_ticket = proto_ticket
    else:
        if is_plugin_path:
            return None, False, ""
        raw_ticket = ws.query_params.get("relay_ticket", "")
    try:
        info = consume_ticket(raw_ticket)
    except TicketInvalid:
        return None, False, ""
    admitted = admitted_with(info)
    if ticket_refusal(info, RELAY_SOCKET, auth_required=bool(getattr(state, "auth_required", False))) is not None or admitted is None:
        return None, False, ""
    bound_profile = ""
    if proto_reason == "ok":
        bound_profile = str(info.get("remote_profile") or "")
        if (
            info.get("plugin") != plugin_name
            or info.get("connection_id") != connection_id
            or not _relay_plugin_profile_matches(ws, bound_profile)
        ):
            return None, False, ""
    elif info.get("plugin") is not None:
        return None, False, ""
    # Only identity fields ride into the connection's identity mapping; server-side ticket
    # context (portal token, login credential for the gateway's forward-token check) stays off
    # the identity contract and is carried by its own private attribute (Req 21b).
    identity = {"user_id": info.get("user_id"), "provider": info.get("provider")}
    if info.get("issuer"):
        identity["issuer"] = info["issuer"]
    if info.get("portal_token"):
        identity["portal_token"] = info["portal_token"]
    ws._hermes_auth_identity = identity
    login_proof = info.get("login_proof")
    if isinstance(login_proof, str) and login_proof:
        ws._hermes_ticket_login_proof = login_proof
    return admitted, proto_reason == "ok", bound_profile


def _offered_subprotocols(ws: WebSocket) -> list[str]:
    raw = ws.headers.get("sec-websocket-protocol", "") or ""
    return [value.strip() for value in raw.split(",") if value.strip()]


@router.websocket(_PREFIX + "{connection_id}/{path:path}")
async def relay_ws(ws: WebSocket, connection_id: str, path: str) -> None:
    from websockets.asyncio.client import connect
    from websockets.exceptions import WebSocketException
    from websockets.typing import Origin, Subprotocol

    from hermes_cli.web_server_boundary import _PLUGIN_WS_PROTOCOL, _PLUGIN_WS_TICKET_PROTOCOL_PREFIX
    from hermes_cli.web_session_sockets import track
    from hermes_cli.web_host_terminal_ssh import serve_ssh_terminal

    raw_target = _target(ws.scope, connection_id, drop_query=_CREDENTIAL_QUERY)
    admitted, plugin_subprotocol, bound_profile = _admit_browser(ws, connection_id, path, raw_target)
    plugin_name = _relay_plugin_name(path, raw_target) if plugin_subprotocol else ""
    try:
        if admitted is not None and path == "api/host-terminal":
            if await serve_ssh_terminal(ws, connection_id, admitted):
                return
        actor = str((getattr(ws, "_hermes_auth_identity", None) or {}).get("portal_token") or "")
        row = await _resolve(ws.app.state, connection_id, actor_token=actor) if admitted is not None and raw_target else None
        target = raw_target if row else None
        if not target or row is None:
            credential = None
        elif plugin_subprotocol:
            credential = await reach.plugin_socket_credential(row, plugin_name, bound_profile or None)
        else:
            credential = await reach.socket_credential(row, f"/{path}")
    except (reach.Unreachable, httpx.HTTPError, ValueError) as exc:
        _log.info("Gateway relay socket to %s refused before dialing: %s", connection_id, exc)
        await ws.close(code=4403)
        return
    if admitted is None or row is None or target is None or credential is None:
        await ws.close(code=4401)
        return
    track(ws, admitted)
    named = reach.entry_url(connection_id)
    parts = urllib.parse.urlsplit(row.base_url)
    base_ws_url = f"{'wss' if parts.scheme == 'https' else 'ws'}://{parts.netloc}{parts.path}{target}"
    if plugin_subprotocol:
        # Strip this gateway's own relay ticket before dialing the target gateway.
        base_offered = [
            value for value in _offered_subprotocols(ws)
            if value != _PLUGIN_WS_PROTOCOL and not value.startswith(_PLUGIN_WS_TICKET_PROTOCOL_PREFIX)
        ]
    else:
        base_offered = _offered_subprotocols(ws)
    if credential[0] == "subprotocol":
        url = base_ws_url
        offered = [
            Subprotocol(value)
            for value in [*base_offered, _PLUGIN_WS_PROTOCOL, f"{_PLUGIN_WS_TICKET_PROTOCOL_PREFIX}{credential[1]}"]
        ]
    else:
        joiner = "&" if "?" in target else "?"
        url = f"{base_ws_url}{joiner}{credential[0]}={urllib.parse.quote(credential[1], safe='')}"
        offered = [Subprotocol(value) for value in base_offered]
    extra = {k: v for k, v in row.headers.items() if k.lower() not in {"x-hermes-session-token", "authorization"}}
    try:
        # Match relay_client(trust_env=False): saved targets (incl. SSH loopback tunnels) dial direct.
        upstream = await connect(url, subprotocols=offered or None, additional_headers=extra or None,
                                 origin=Origin(f"{parts.scheme}://{parts.netloc}"), max_size=_MAX_FRAME,
                                 open_timeout=15, compression=None, proxy=None)
    except (OSError, TimeoutError, WebSocketException) as exc:  # refused there, or unreachable
        _log.info("Gateway relay socket to %s%s refused: %s", row.base_url, path, type(exc).__name__)
        await ws.close(code=4403)
        return
    try:
        await ws.accept(subprotocol=_PLUGIN_WS_PROTOCOL if plugin_subprotocol else upstream.subprotocol)
        with _live_lock:
            _live[id(ws)] = (weakref.ref(ws), asyncio.get_running_loop(), connection_id)
        # Remove forgets the entry, then closes its live sockets; one removed during the dial missed this one.
        if reach.entry_url(connection_id) != named:
            await _close(ws, 4404, "Gateway removed")
            return
        await _pump(ws, upstream)
    finally:
        with _live_lock:
            _live.pop(id(ws), None)
        with contextlib.suppress(Exception):  # health: allow BLE001 -- shutdown/cancel must never leak upstream
            await asyncio.shield(upstream.close())


async def _pump(ws: WebSocket, upstream) -> None:
    from websockets.exceptions import ConnectionClosed

    async def browser_to_gateway() -> tuple[str, int, str]:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return "browser", int(message.get("code") or 1000), str(message.get("reason") or "")
            data = message.get("bytes")
            if data is None:
                data = message.get("text")
            if data is None:
                continue
            try:
                await upstream.send(data)
            except ConnectionClosed:
                return "gateway", upstream.close_code or 1006, upstream.close_reason or ""

    async def gateway_to_browser() -> tuple[str, int, str]:
        with contextlib.suppress(ConnectionClosed):
            async for message in upstream:
                if isinstance(message, bytes):
                    await ws.send_bytes(message)
                else:
                    await ws.send_text(message)
        return "gateway", upstream.close_code or 1006, upstream.close_reason or ""

    to_gateway = asyncio.create_task(browser_to_gateway())
    to_browser = asyncio.create_task(gateway_to_browser())
    tasks = (to_gateway, to_browser)
    side, code, reason = "relay", 1011, ""
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        winner = to_browser if to_browser in done else to_gateway
        side, code, reason = winner.result()
    except Exception:  # health: allow BLE001 -- broken browser leg closes both ends
        side, code, reason = "relay", 1011, ""
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    if side == "browser":
        close_code = 1000 if code in {1005, 1006} else _sendable(code)
        with contextlib.suppress(Exception):  # health: allow BLE001 -- upstream may already be closing
            await upstream.close(code=close_code, reason=_reason_text(reason))
        return
    if side == "gateway":
        await _close(ws, _sendable(code), reason)
    with contextlib.suppress(Exception):  # health: allow BLE001 -- best-effort upstream teardown
        await upstream.close()
