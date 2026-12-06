"""Hermes Cloud machines: ``/api/cloud/machines`` and ``/api/cloud/agents*``.

The gateway the app is attached to (the local gateway for Desktop, the serving gateway for the
Webapp) holds this install's Nous login, its listing, the auto-saved Cloud rows and the machine
passes: :mod:`hermes_cli.cloud_agents`. ``?profile=`` picks whose install sign-in is listed.
Errors are ``{detail: {code, message, ...}}``.
"""

from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from hermes_cli import cloud_agents
from hermes_cli.cloud_agents import machines
from hermes_cli.cloud_agents.portal import CloudAgentsError
from hermes_cli.cloud_agents.self_id import own_identity
from hermes_cli.web_models import CloudMachinesRefresh
from hermes_cli.web_routers._common import config_scoped_to_thread

router = APIRouter()
_NO_STORE = {"Cache-Control": "no-store"}


async def _cloud(profile: Optional[str], fn: Callable[[], Any],
                 headers: Optional[dict[str, str]] = None) -> Any:
    """``fn`` on a worker thread under the request's profile scope; a refusal becomes
    ``{detail: {code, message, ...}}``."""
    try:
        return await config_scoped_to_thread(profile, fn)
    except CloudAgentsError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail(), headers=headers) from None


@router.get("/api/cloud/machines")
async def cloud_machines(request: Request, profile: Optional[str] = None):
    """The install account and its cached listing; a listing older than 60 s re-lists in the background."""
    state = request.app.state
    return await _cloud(profile, lambda: machines.snapshot(own_identity(state)))


@router.post("/api/cloud/machines/refresh")
async def refresh_cloud_machines(request: Request, body: Optional[CloudMachinesRefresh] = None,
                                 profile: Optional[str] = None):
    state = request.app.state
    account_id = body.accountId if body else None
    return await _cloud(profile, lambda: machines.refresh(account_id, own_identity(state)))


@router.get("/api/cloud/agents")
async def list_cloud_agents(org: Optional[str] = None, account: Optional[str] = None,
                            profile: Optional[str] = None):
    return await _cloud(profile, lambda: cloud_agents.discover(org, account))


@router.post("/api/cloud/agents/{agent_id}/start")
async def start_cloud_agent(agent_id: str, request: Request, account: Optional[str] = None,
                            profile: Optional[str] = None):
    state = request.app.state
    status, body = await _cloud(profile, lambda: cloud_agents.start_agent(
        cloud_agents.checked_agent_id(agent_id), account, own_identity(state)))
    return JSONResponse(body, status_code=status)


@router.post("/api/cloud/agents/{agent_id}/token")
async def mint_cloud_agent_token(agent_id: str, response: Response, account: Optional[str] = None,
                                 profile: Optional[str] = None):
    """A machine pass (agent-audience token) minted from the install account's sign-in; never cached."""
    response.headers.update(_NO_STORE)
    return await _cloud(profile, lambda: cloud_agents.mint_agent_token(
        cloud_agents.checked_agent_id(agent_id), account), headers=_NO_STORE)
