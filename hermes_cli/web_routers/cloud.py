"""Hermes Cloud machines: ``/api/cloud/machines`` and ``/api/cloud/agents*``.

The gateway the app is attached to (the local gateway for Desktop, the serving gateway for the
Webapp) holds this install's Nous login, its listing, the auto-saved Cloud rows and the machine
passes: :mod:`hermes_cli.cloud_agents`. The Nous sign-in is global, so every route runs under the
DEFAULT profile's scope (its login, its record of install accounts), whichever profile the request
names or the dashboard is bound to; the gateway-connections store is the shared root file.
Errors are ``{detail: {code, message, ...}}``.
"""

from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from hermes_cli.web_models import CloudAgentTokenRequest, CloudMachinesRefresh
from hermes_cli.web_routers._common import config_scoped_to_thread

router = APIRouter()
_NO_STORE = {"Cache-Control": "no-store"}


async def _cloud(fn: Callable[[], Any], headers: Optional[dict[str, str]] = None) -> Any:
    """``fn`` on a worker thread under the default profile's scope; a refusal becomes
    ``{detail: {code, message, ...}}``."""
    from hermes_cli.cloud_agents.portal import CloudAgentsError
    try:
        return await config_scoped_to_thread("default", fn)
    except CloudAgentsError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail(), headers=headers) from None


@router.get("/api/cloud/machines")
async def cloud_machines(request: Request):
    """The install account and its cached listing; a listing older than 60 s re-lists in the background."""
    from hermes_cli.cloud_agents import machines
    from hermes_cli.cloud_agents.self_id import own_identity
    state = request.app.state
    return await _cloud(lambda: machines.snapshot(own_identity(state)))


@router.post("/api/cloud/machines/refresh")
async def refresh_cloud_machines(request: Request, body: Optional[CloudMachinesRefresh] = None):
    from hermes_cli.cloud_agents import machines
    from hermes_cli.cloud_agents.self_id import own_identity
    state = request.app.state
    account_id = body.accountId if body else None
    return await _cloud(lambda: machines.refresh(account_id, own_identity(state)))


@router.get("/api/cloud/agents")
async def list_cloud_agents(org: Optional[str] = None, account: Optional[str] = None):
    from hermes_cli import cloud_agents
    return await _cloud(lambda: cloud_agents.discover(org, account))


@router.post("/api/cloud/agents/{agent_id}/start")
async def start_cloud_agent(agent_id: str, request: Request, account: Optional[str] = None):
    from hermes_cli import cloud_agents
    from hermes_cli.cloud_agents.self_id import own_identity
    state = request.app.state
    status, body = await _cloud(lambda: cloud_agents.start_agent(
        cloud_agents.checked_agent_id(agent_id), account, own_identity(state)))
    return JSONResponse(body, status_code=status)


@router.post("/api/cloud/agents/{agent_id}/connect")
async def connect_cloud_agent(agent_id: str, request: Request, account: Optional[str] = None):
    from hermes_cli import cloud_agents
    from hermes_cli.cloud_agents.self_id import own_identity
    state = request.app.state
    return await _cloud(lambda: cloud_agents.connect_agent(
        cloud_agents.checked_agent_id(agent_id), account, own_identity(state)))


@router.post("/api/cloud/agents/{agent_id}/token")
async def mint_cloud_agent_token(agent_id: str, request: Request, response: Response, account: Optional[str] = None,
                                 body: Optional[CloudAgentTokenRequest] = None):
    """A machine pass (agent-audience token) for the install account, from the relay's pass cache:
    repeat calls reuse one portal mint until ~60 s before it expires, except the pass the body names
    as ``rejectedToken`` (the machine answered 401 to it), which is re-minted. Never HTTP-cached."""
    from hermes_cli import cloud_agents
    from hermes_cli.cloud_agents.passes import actor_of
    response.headers.update(_NO_STORE)
    rejected = (body.rejectedToken if body else None) or ""
    actor = actor_of(getattr(request.state, "session", None))
    return await _cloud(lambda: cloud_agents.mint_agent_token(
        cloud_agents.checked_agent_id(agent_id), account, rejected, actor), headers=_NO_STORE)
