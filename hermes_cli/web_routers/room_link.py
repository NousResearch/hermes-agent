"""RoomLink over a saved machine: ``/api/room-link/...`` carries another machine's group-chat calls to
this machine's gateway.

The other machine is signed in here like any saved-machine client (this web server's own sign-in gate
runs first), so ``Authorization`` holds that sign-in and the room grant travels in
``X-Hermes-Room-Grant``. Only the RoomLink routes pass, only with a grant, and the gateway receives
the grant alone: none of the caller's credentials, cookies or other headers. The gateway verifies it.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional
import urllib.parse

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from gateway.hosted_room_peer import ROOM_GRANT_HEADER, ROOM_LINK_PREFIX, ROOM_LINK_ROUTES
from hermes_cli.web_routers.peer import _MAX_BODY_BYTES, _NOT_SENT, _gateway_client, _parse

_log = logging.getLogger(__name__)
router = APIRouter()

_FORWARDED_HEADERS = ("content-type", "idempotency-key", "user-agent")
_WAKE_SECONDS = 20.0  # inside the calling home's own 30 s; its retry finds a slower start ready
_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=60.0, pool=10.0)


def _refusal(code: str, message: str, status: int) -> JSONResponse:
    # The gateway's own error envelope: the calling home reads ``error.code``.
    return JSONResponse({"error": {"message": message, "type": "room_link_error", "code": code}}, status_code=status)


def _allowed(method: str, segments: list[str]) -> bool:
    if any("/" in s or "\\" in s for s in segments):  # an encoded slash is never one segment
        return False
    for route_method, path in ROOM_LINK_ROUTES:
        parts = path.strip("/").split("/")
        if route_method == method and len(parts) == len(segments) and all(
                part == "{run_id}" or part == segment for part, segment in zip(parts, segments)):
            return True
    return False


def _target(profile: Optional[str], actor_subject: Optional[str] = None,
            credential: Optional[str] = None) -> Optional[str]:
    """Loopback base URL of the gateway listener that answers RoomLink for *profile* (None: the profile
    this server runs as), " " while no gateway answers, None for a profile not on this machine. Blocks:
    call it off the event loop. ``actor_subject`` is the dashboard login the gateway owner gate judges
    (Req 17; empty without a verified login); ``credential`` is its access token for the
    gateway-signed forward token (Req 21b); never logged."""
    from gateway.control_socket import query_gateway_control_checked, signed_forward_params
    from gateway.room_link_listener import TARGET_VERB
    from hermes_cli import profiles, web_server_cron as cron, web_server_session_relay as session_relay
    from hermes_cli.gateway_runtime import attachable
    if profile is None:
        name, home = cron._cron_profile_home(None)
    else:
        name = profiles.normalize_profile_name(profile)
        if not profiles.profile_exists(name):
            return None
        home = profiles.get_profile_dir(name)
    for woken in (False, True):
        multiplex, _, listener_home = cron._gateway_listener(name, home)
        params = signed_forward_params(listener_home, {"home": str(home)},
                                       actor_subject if actor_subject is not None else "",
                                       credential, timeout=5.0)
        answer, reached = query_gateway_control_checked(listener_home, TARGET_VERB, params=params, timeout=5.0)
        if base := (answer or {}).get("base"):
            return f"{base}/p/{name}" if multiplex and name != "default" else base
        # A gateway this server started for its chats ends itself once idle: wake it as a chat does.
        if reached or woken or not attachable(session_relay._resolve_gateway(home, _WAKE_SECONDS)):
            break
    return ""


async def _body(request: Request) -> Optional[bytes]:
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > _MAX_BODY_BYTES:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


@router.api_route(ROOM_LINK_PREFIX + "{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
                  include_in_schema=False)
async def room_link_forward(request: Request, path: str) -> Response:
    parsed = _parse(request.scope, ROOM_LINK_PREFIX)
    if parsed is None or "/" in (parsed[0] or "") or not _allowed(request.method, parsed[1]):
        return _refusal("not_found", "RoomLink does not carry that path.", 404)
    grant = request.headers.get(ROOM_GRANT_HEADER, "").strip()
    if not grant or any(c.isspace() for c in grant):
        return _refusal("room_grant_required", "A room grant is required.", 401)
    profile, segments = parsed
    from gateway.toolset_access import dashboard_login_proof
    actor, credential = dashboard_login_proof(request)
    base = await asyncio.to_thread(_target, profile, actor, credential)
    if base is None:
        return _refusal("profile_unknown", "This machine has no such profile.", 404)
    if not base:
        return _refusal("gateway_unavailable", "Hermes is not running on this machine yet.", 503)
    content = await _body(request)
    if content is None:
        return _refusal("request_too_large", "The request body is too large.", 413)
    headers = {name: request.headers[name] for name in _FORWARDED_HEADERS if name in request.headers}
    headers["Authorization"] = f"HermesRoom {grant}"
    url = base + "/" + "/".join(urllib.parse.quote(segment, safe="") for segment in segments)
    try:
        answer = await _gateway_client(request.app.state).request(
            request.method, url, headers=headers, content=content or None, timeout=_TIMEOUT)
    except _NOT_SENT as exc:
        _log.info("room link: gateway listener %s unreachable: %s", base, exc)
        return _refusal("gateway_unavailable", "Hermes is not running on this machine yet.", 503)
    except httpx.HTTPError as exc:  # sent, then no answer: the request may have been carried out
        _log.warning("room link: gateway dropped %s %s: %s", request.method, "/".join(segments), exc)
        return _refusal("gateway_dropped", "Hermes on this machine dropped the request before answering.", 502)
    kept = {name: answer.headers[name] for name in ("content-type", "retry-after") if name in answer.headers}
    return Response(answer.content, status_code=answer.status_code, headers=kept)
