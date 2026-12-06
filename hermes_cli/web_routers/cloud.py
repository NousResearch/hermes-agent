"""Hermes Cloud machines: ``/api/cloud/machines``, ``/api/cloud/accounts*`` and ``/api/cloud/agents*``.

The gateway the app is attached to (the local gateway for Desktop, the serving gateway for the
Webapp) holds the Nous accounts, their listings, the auto-saved Cloud rows and the machine passes:
:mod:`hermes_cli.cloud_agents`. Accounts are root-scoped; ``?profile=`` picks whose install sign-in
is the ``install`` account. Errors are ``{detail: {code, message, ...}}``. Behind dashboard auth an
added account is served only to the principal that added it (:mod:`hermes_cli.cloud_agents.owner`).
"""

from typing import Any, Callable, Optional

from fastapi import APIRouter, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from hermes_cli import cloud_agents
from hermes_cli.cloud_agents import accounts, machines, owner, signin
from hermes_cli.cloud_agents.portal import CloudAgentsError
from hermes_cli.cloud_agents.self_id import own_identity
from hermes_cli.web_models import CloudAgentCreate, CloudMachinesRefresh
from hermes_cli.web_routers._common import config_scoped_to_thread

router = APIRouter()
_NO_STORE = {"Cache-Control": "no-store"}


async def _cloud(request: Request, profile: Optional[str], fn: Callable[[], Any],
                 headers: Optional[dict[str, str]] = None) -> Any:
    """``fn`` under the request's profile scope, acting as its dashboard principal; a refusal
    becomes ``{detail: {code, message, ...}}``."""
    owner.bind(owner.of_request(request.app.state, request.state))
    try:
        return await config_scoped_to_thread(profile, fn)
    except CloudAgentsError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail(), headers=headers) from None


@router.get("/api/cloud/machines")
async def cloud_machines(request: Request, profile: Optional[str] = None):
    """Every account and its cached listing; a listing older than 60 s re-lists in the background."""
    state = request.app.state
    return await _cloud(request, profile, lambda: machines.snapshot(own_identity(state)))


@router.post("/api/cloud/machines/refresh")
async def refresh_cloud_machines(request: Request, body: Optional[CloudMachinesRefresh] = None,
                                 profile: Optional[str] = None):
    state = request.app.state
    account_id = body.accountId if body else None
    return await _cloud(request, profile, lambda: machines.refresh(account_id, own_identity(state)))


@router.post("/api/cloud/accounts/sign-in")
async def start_cloud_sign_in(request: Request, response: Response, profile: Optional[str] = None):
    """Start a Nous device-code sign-in that adds an account: the code and link to show."""
    response.headers.update(_NO_STORE)
    return await _cloud(request, profile, lambda: signin.start(accounts.portal_base_url()), headers=_NO_STORE)


@router.get("/api/cloud/accounts/sign-in/{flow_id}")
async def poll_cloud_sign_in(flow_id: str, request: Request, response: Response, profile: Optional[str] = None):
    response.headers.update(_NO_STORE)
    state = request.app.state
    return await _cloud(request, profile, lambda: signin.poll(flow_id, own_identity(state)), headers=_NO_STORE)


@router.delete("/api/cloud/accounts/sign-in/{flow_id}", status_code=204)
async def cancel_cloud_sign_in(flow_id: str, request: Request):
    owner.bind(owner.of_request(request.app.state, request.state))
    signin.cancel(flow_id)
    return Response(status_code=204)


@router.delete("/api/cloud/accounts/{account_id}")
async def remove_cloud_account(account_id: str, request: Request, profile: Optional[str] = None):
    """Forget an added account and the rows the gateway auto-saved for it; the snapshot after."""
    state = request.app.state

    def remove():
        cloud_agents.remove_account(account_id)
        return machines.build(own_identity(state))
    return await _cloud(request, profile, remove)


@router.get("/api/cloud/agents")
async def list_cloud_agents(request: Request, org: Optional[str] = None, account: Optional[str] = None,
                            profile: Optional[str] = None):
    return await _cloud(request, profile, lambda: cloud_agents.discover(org, account))


@router.get("/api/cloud/agents/eligibility")
async def cloud_agent_eligibility(request: Request, account: Optional[str] = None, profile: Optional[str] = None):
    return await _cloud(request, profile, lambda: cloud_agents.eligibility(account))


@router.post("/api/cloud/agents", status_code=202)
async def create_cloud_agent(request: Request, body: CloudAgentCreate, account: Optional[str] = None,
                             profile: Optional[str] = None,
                             idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key")):
    """Create a machine; the caller's Idempotency-Key (header, else body) is the only client value sent on."""
    def create():
        return cloud_agents.create_agent(cloud_agents.CreateRequest(
            name=body.name, size=body.size, model=body.model,
            idempotency_key=cloud_agents.checked_idempotency_key(idempotency_key or body.idempotencyKey)), account)
    return await _cloud(request, profile, create)


@router.get("/api/cloud/agents/{agent_id}")
async def get_cloud_agent(agent_id: str, request: Request, account: Optional[str] = None,
                          profile: Optional[str] = None):
    return await _cloud(request, profile, lambda: cloud_agents.get_agent(
        cloud_agents.checked_agent_id(agent_id), account))


@router.post("/api/cloud/agents/{agent_id}/start")
async def start_cloud_agent(agent_id: str, request: Request, account: Optional[str] = None,
                            profile: Optional[str] = None):
    status, body = await _cloud(request, profile, lambda: cloud_agents.start_agent(
        cloud_agents.checked_agent_id(agent_id), account))
    return JSONResponse(body, status_code=status)


@router.post("/api/cloud/agents/{agent_id}/token")
async def mint_cloud_agent_token(agent_id: str, request: Request, response: Response, account: Optional[str] = None,
                                 profile: Optional[str] = None):
    """A machine pass (agent-audience token) minted from *account*'s sign-in; never cached."""
    response.headers.update(_NO_STORE)
    return await _cloud(request, profile, lambda: cloud_agents.mint_agent_token(
        cloud_agents.checked_agent_id(agent_id), account), headers=_NO_STORE)
