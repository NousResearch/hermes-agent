"""Adding a Nous account from the Machines page: the device-code sign-in (client ``hermes-cli``).

The same flow as ``hermes auth login nous`` (``auth_device_flow._request_device_code`` and the same
token endpoint), driven over REST: start issues the code + link, each poll asks the token endpoint
at most once per the portal's interval, and approval stores an ``added`` account
(:mod:`hermes_cli.cloud_agents.accounts`) keyed ``{sub}:{org id}``, lists its machines and syncs
them. It never writes ``providers.nous``. Flows live in this process until they settle; a flow
belongs to the dashboard principal that started it (:mod:`hermes_cli.cloud_agents.owner`), and a
flow cancelled while its approval was being redeemed stores nothing (the store and the cancel take
the same lock).
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Optional

import httpx

from hermes_cli.cloud_agents import accounts, machines, owner, portal
from hermes_cli.cloud_agents.portal import CloudAgentsError, Session
from hermes_cli.cloud_agents.self_id import SelfIdentity

_TIMEOUT_S = 15.0
_DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
#: Token-endpoint ``error`` -> flow status.
_SETTLED = {"access_denied": "denied", "expired_token": "expired"}


@dataclass(frozen=True)
class Flow:
    id: str
    device_code: str
    portal: str
    interval: float
    deadline: float
    next_poll: float
    owner: Optional[str] = None
    result: Optional[dict] = None


_flows: dict[str, Flow] = {}
_lock = threading.Lock()


def _scope() -> str:
    """Adding an account is the user asking to manage that account's machines, so it requests the Cloud
    scope even on a Hermes Cloud machine (whose own install login never does, ``auth_nous.nous_install_scope``)."""
    from hermes_cli.auth_constants import DEFAULT_NOUS_SCOPE, NOUS_CLOUD_AGENTS_MANAGE_SCOPE

    return f"{DEFAULT_NOUS_SCOPE} {NOUS_CLOUD_AGENTS_MANAGE_SCOPE}"


def start(portal_url: str) -> dict[str, Any]:
    from hermes_cli.auth_device_flow import _request_device_code

    try:
        with httpx.Client(timeout=_TIMEOUT_S) as client:
            data = _request_device_code(client=client, portal_base_url=portal_url, client_id=portal.CLIENT_ID,
                                        scope=_scope())
    except (httpx.HTTPError, ValueError) as exc:
        raise CloudAgentsError(f"Nous Portal did not start a sign-in: {exc}", 502, "portal_unreachable") from None
    now = time.monotonic()
    flow = Flow(id=secrets.token_urlsafe(16), device_code=str(data["device_code"]), portal=portal_url,
                interval=max(1.0, float(data["interval"])), deadline=now + float(data["expires_in"]), next_poll=now,
                owner=owner.current())
    with _lock:
        _flows[flow.id] = flow
    return {"flowId": flow.id, "userCode": data["user_code"], "verificationUri": data["verification_uri"],
            "verificationUriComplete": data["verification_uri_complete"], "expiresIn": int(data["expires_in"]),
            "interval": int(flow.interval)}


def cancel(flow_id: str) -> None:
    with _lock:
        if (flow := _flows.get(flow_id)) is not None and flow.owner == owner.current():
            del _flows[flow_id]


def _get(flow_id: str) -> Flow:
    with _lock:
        flow = _flows.get(flow_id)
    if flow is None or flow.owner != owner.current():
        raise CloudAgentsError("No such sign-in (it finished or was cancelled).", 404, "unknown_sign_in")
    return flow


def _put(flow: Flow) -> None:
    with _lock:
        if flow.id in _flows:
            _flows[flow.id] = flow


def _ask(flow: Flow) -> httpx.Response:
    try:
        with httpx.Client(timeout=_TIMEOUT_S) as client:
            return client.post(f"{flow.portal}/api/oauth/token", data={
                "grant_type": _DEVICE_GRANT, "client_id": portal.CLIENT_ID, "device_code": flow.device_code})
    except httpx.HTTPError as exc:
        raise CloudAgentsError(f"Could not reach Nous Portal: {exc}", 502, "portal_unreachable") from None


def _org_from(session: Session, claims: dict) -> tuple[Optional[dict], dict]:
    body = portal.discover(session)
    org = body.get("org")
    if not org and isinstance(claims.get("org_id"), str):
        org = {"id": claims["org_id"], "slug": None, "name": claims["org_id"], "isPersonal": False, "role": "MEMBER"}
    return org, body


def _finish(flow: Flow, token: dict, is_self: SelfIdentity) -> dict[str, Any]:
    access = str(token["access_token"])
    claims = portal.token_claims(access)
    sub = claims.get("sub")
    session = Session(access, flow.portal)
    try:
        org, body = _org_from(session, claims)
    except CloudAgentsError as exc:
        return {"status": "error", "message": str(exc)}
    if not isinstance(sub, str) or not sub or not org:
        return {"status": "error", "message": "Nous Portal did not say which account and team signed in."}
    label = next((claims[k] for k in ("email", "name") if isinstance(claims.get(k), str) and claims[k]), None)
    with _lock:
        if flow.id not in _flows:  # cancelled (or replaced) while the approval was being redeemed
            return {"status": "cancelled"}
        account = accounts.save_added({
            "id": accounts.account_key(sub, org["id"]), "userId": sub, "label": label, "org": org,
            "portal": flow.portal, "accessToken": access, "refreshToken": token.get("refresh_token"),
            "scope": token.get("scope"), "expiresAt": time.time() + float(token.get("expires_in") or 900)})
    if not body.get("needsOrgSelection"):
        machines.ingest(account, body, is_self)
    return {"status": "done", "account": account.public()}


def _answer(flow: Flow, response: httpx.Response, is_self: SelfIdentity) -> Optional[dict[str, Any]]:
    body = portal.json_body(response)
    if response.status_code == 200 and isinstance(body.get("access_token"), str):
        return _finish(flow, body, is_self)
    error = str(body.get("error") or "")
    if error == "slow_down":
        _put(replace(flow, interval=min(flow.interval + 1, 30.0)))
    if error in ("authorization_pending", "slow_down") or response.status_code >= 500:
        return None
    if error in _SETTLED:
        return {"status": _SETTLED[error]}
    return {"status": "error", "message": portal.portal_message(response, body)}


def poll(flow_id: str, is_self: SelfIdentity) -> dict[str, Any]:
    """``{status: pending|done|denied|expired|error, account?, message?}``; one token request at
    most per interval, the settled answer repeated to later polls."""
    flow = _get(flow_id)
    now = time.monotonic()
    if flow.result is not None:
        return flow.result
    if now >= flow.deadline:
        result: Optional[dict] = {"status": "expired"}
    elif now < flow.next_poll:
        return {"status": "pending"}
    else:
        _put(replace(flow, next_poll=now + flow.interval))
        result = _answer(_get(flow_id), _ask(flow), is_self)
    if result is None:
        return {"status": "pending"}
    _put(replace(_get(flow_id), result=result))
    return result
