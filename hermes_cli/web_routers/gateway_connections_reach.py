"""OAuth sign-in and SSH reach for the Webapp's saved gateway connections.

Beside ``/api/gateway-connections`` (lane store's router), on the same surface and behind the same
sign-in gate:

- ``GET|DELETE /api/gateway-connections/{id}/oauth``: sign-in status (never a token) / sign out;
- ``POST /api/gateway-connections/{id}/oauth/start``: the remote's authorize URL for the browser
  to open; its redirect comes back to ``/webapp/gateway-connections/oauth/callback`` here;
- ``POST /api/gateway-connections/{id}/oauth/complete {url}``: finish from a pasted redirect
  address (the browser was on another machine, so the redirect reached that machine's loopback);
- ``GET|POST|DELETE /api/gateway-connections/{id}/ssh``: tunnel status / bring it up / tear it
  down together with the owned remote serve.
"""

from __future__ import annotations

from typing import Any, Callable

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool

from hermes_cli import gateway_connections as store
from hermes_cli import gateway_connections_oauth as oauth
from hermes_cli import gateway_connections_ssh as ssh
from hermes_cli.dashboard_auth.prefix import prefix_from_request
from hermes_cli.oauth_callback_page import CALLBACK_SECURITY_HEADERS, render_oauth_callback_page

router = APIRouter()

_STATUS: tuple[tuple[type, int], ...] = (
    (store.NoSuchConnection, 404),
    (store.ConnectionStoreError, 400),
    (store.ConnectionStoreBusy, 503),
    (oauth.NotSignedIn, 401),
    (oauth.OAuthSignInError, 502),
    (ssh.SshReachError, 502),
)


def http_error(exc: Exception) -> HTTPException | None:
    for kind, status in _STATUS:
        if isinstance(exc, kind):
            detail: Any = str(exc)
            if isinstance(exc, ssh.SshReachError):
                detail = {"message": str(exc), "kind": exc.kind}
            return HTTPException(status_code=status, detail=detail)
    return None


async def _call(fn: Callable[[], Any]) -> Any:
    try:
        return await run_in_threadpool(fn)
    except Exception as exc:
        mapped = http_error(exc)
        if mapped is None:
            raise
        raise mapped from exc


def _ssh_entry(connection_id: str) -> dict:
    entry = store.find_connection(connection_id)
    if entry is None:
        raise store.NoSuchConnection(f'No connection with id "{connection_id}".')
    if entry.get("kind") != "ssh":
        raise store.ConnectionStoreError(f'"{entry.get("label")}" is not an SSH connection.')
    return entry


# ── OAuth ────────────────────────────────────────────────────────────────────


@router.get("/api/gateway-connections/{connection_id}/oauth")
async def oauth_status(connection_id: str) -> dict:
    return {"ok": True, **await _call(lambda: oauth.sign_in_status(connection_id))}


@router.post("/api/gateway-connections/{connection_id}/oauth/start")
async def oauth_start(connection_id: str, request: Request, body: dict = Body(default={})) -> dict:
    state = request.app.state
    port = getattr(state, "bound_port", None)
    if not port:
        raise HTTPException(status_code=503, detail="This gateway's listener has not bound a port yet.")
    provider = str(body.get("provider") or "") if isinstance(body, dict) else ""
    started = await _call(lambda: oauth.start_sign_in(
        connection_id, bound_host=str(getattr(state, "bound_host", "") or ""), bound_port=int(port),
        provider=provider))
    return {"ok": True, **started}


@router.post("/api/gateway-connections/{connection_id}/oauth/complete")
async def oauth_complete(connection_id: str, body: dict = Body(...)) -> dict:
    url = str(body.get("url") or "") if isinstance(body, dict) else ""
    # The flight is matched to this connection before its code is redeemed (a mismatch is a 400
    # that leaves the other connection's flight usable).
    return {"ok": True, **await _call(lambda: oauth.complete_from_url(url, connection_id=connection_id))}


@router.delete("/api/gateway-connections/{connection_id}/oauth")
async def oauth_sign_out(connection_id: str) -> dict:
    await _call(lambda: oauth.sign_out(connection_id))
    return {"ok": True}


@router.get(oauth.CALLBACK_PATH)
async def oauth_callback(
    request: Request, code: str = "", state: str = "", error: str = "", error_description: str = "",
):
    """The loopback redirect the remote sends the browser to. Answers a page only: the tokens stay
    on this server."""
    try:
        await run_in_threadpool(lambda: oauth.complete_sign_in(
            code=code, state=state, error=error, error_description=error_description))
    except (oauth.OAuthSignInError, store.NoSuchConnection, store.ConnectionStoreError,
            store.ConnectionStoreBusy):
        page = render_oauth_callback_page(
            heading="Sign-in failed.",
            subtitle="Return to Hermes Agent and try signing in again.",
            status="error",
            pill="Gateway connection",
            prefix=prefix_from_request(request),
        )
        return HTMLResponse(page, status_code=400, headers=CALLBACK_SECURITY_HEADERS)
    page = render_oauth_callback_page(
        heading="Signed in.",
        subtitle="You can close this tab and return to Hermes Agent.",
        status="success",
        pill="Gateway connection",
        prefix=prefix_from_request(request),
    )
    return HTMLResponse(page, headers=CALLBACK_SECURITY_HEADERS)


# ── SSH ──────────────────────────────────────────────────────────────────────


def _tunnel_view(connection_id: str) -> dict:
    status = ssh.tunnel_status(connection_id)
    return {"ok": True, "connected": status is not None, **(status or {})}


@router.get("/api/gateway-connections/{connection_id}/ssh")
async def ssh_status(connection_id: str) -> dict:
    return await _call(lambda: (_ssh_entry(connection_id), _tunnel_view(connection_id))[1])


@router.post("/api/gateway-connections/{connection_id}/ssh")
async def ssh_connect(connection_id: str) -> dict:
    return await _call(lambda: (ssh.ensure_tunnel(_ssh_entry(connection_id)), _tunnel_view(connection_id))[1])


@router.delete("/api/gateway-connections/{connection_id}/ssh")
async def ssh_disconnect(connection_id: str) -> dict:
    return {"ok": True, "disconnected": await _call(lambda: ssh.disconnect(connection_id))}
