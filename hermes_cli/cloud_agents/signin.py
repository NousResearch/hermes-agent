"""Adding a Nous account from the Machines page: the device-code sign-in (client ``hermes-cli``).

The same flow as ``hermes auth login nous`` (``auth_device_flow._request_device_code`` and the same
token endpoint), driven over REST: start issues the code + link, each poll asks the token endpoint
at most once per the portal's interval, and approval stores an ``added`` account
(:mod:`hermes_cli.cloud_agents.accounts`) keyed ``{sub}:{org id}``, lists its machines and syncs
them. It never writes ``providers.nous``. Flows live in a bounded table
(:class:`hermes_cli.cloud_agents.bounded.Table`): a flow belongs to the dashboard principal that
started it (another principal's poll or cancel is told no such sign-in), and a principal holds at
most :data:`MAX_PENDING` pending at a time (one more is refused 429 ``too_many_sign_ins`` before any
portal request). A settled flow keeps its answer, so a retried poll (its reply was lost) gets the
same one, until :data:`SETTLED_KEEP_S` after it settled (or the flow's own deadline, if sooner),
when the table sweeps it; it no longer counts against the cap. A flow cancelled while its approval was being redeemed stores nothing:
the save checks the flow under the table lock, entered only once the account's own lock is held,
so a cancel never waits on an account refresh (and runs off the event loop).
"""

from __future__ import annotations

import secrets
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Iterator, Optional

import httpx

from hermes_cli.cloud_agents import accounts, machines, portal
from hermes_cli.cloud_agents.bounded import Table
from hermes_cli.cloud_agents.portal import CloudAgentsError, Session
from hermes_cli.cloud_agents.self_id import SelfIdentity

_TIMEOUT_S = 15.0
_DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
#: Token-endpoint ``error`` -> flow status.
_SETTLED = {"access_denied": "denied", "expired_token": "expired"}
#: Sign-ins one principal may have open at once (a dialog, a retry, another window).
MAX_PENDING = 3
#: How long a settled flow keeps its answer for a retried poll.
SETTLED_KEEP_S = 120.0


@dataclass(frozen=True)
class Flow:
    id: str
    device_code: str
    portal: str
    interval: float
    deadline: float
    next_poll: float
    #: The settled answer, served to every poll until the entry's deadline.
    result: Optional[dict] = None


_flows: Table[Flow] = Table(cap_per_owner=MAX_PENDING, counts=lambda flow: flow.result is None)


def _too_many() -> CloudAgentsError:
    return CloudAgentsError(f"{MAX_PENDING} sign-ins are already open. Finish or close one first.", 429,
                            "too_many_sign_ins")


def _scope() -> str:
    """Adding an account is the user asking to manage that account's machines, so it requests the Cloud
    scope even on a Hermes Cloud machine (whose own install login never does, ``auth_nous.nous_install_scope``)."""
    from hermes_cli.auth_constants import DEFAULT_NOUS_SCOPE, NOUS_CLOUD_AGENTS_MANAGE_SCOPE

    return f"{DEFAULT_NOUS_SCOPE} {NOUS_CLOUD_AGENTS_MANAGE_SCOPE}"


def start(portal_url: str) -> dict[str, Any]:
    from hermes_cli.auth_device_flow import _request_device_code

    if not _flows.has_room():
        raise _too_many()
    try:
        with httpx.Client(timeout=_TIMEOUT_S) as client:
            data = _request_device_code(client=client, portal_base_url=portal_url, client_id=portal.CLIENT_ID,
                                        scope=_scope())
    except (httpx.HTTPError, ValueError) as exc:
        raise CloudAgentsError(f"Nous Portal did not start a sign-in: {exc}", 502, "portal_unreachable") from None
    now = time.monotonic()
    flow = Flow(id=secrets.token_urlsafe(16), device_code=str(data["device_code"]), portal=portal_url,
                interval=max(1.0, float(data["interval"])), deadline=now + float(data["expires_in"]), next_poll=now)
    if not _flows.add(flow.id, flow, flow.deadline):
        raise _too_many()
    return {"flowId": flow.id, "userCode": data["user_code"], "verificationUri": data["verification_uri"],
            "verificationUriComplete": data["verification_uri_complete"], "expiresIn": int(data["expires_in"]),
            "interval": int(flow.interval)}


def cancel(flow_id: str) -> None:
    _flows.pop(flow_id)


def _unknown() -> CloudAgentsError:
    return CloudAgentsError("No such sign-in (it finished or was cancelled).", 404, "unknown_sign_in")


def _get(flow_id: str) -> Flow:
    flow = _flows.get(flow_id)
    if flow is None:
        raise _unknown()
    return flow


def _put(flow: Flow) -> None:
    _flows.replace(flow.id, flow)


def _ask(flow: Flow) -> httpx.Response:
    try:
        with httpx.Client(timeout=_TIMEOUT_S) as client:
            return client.post(f"{flow.portal}/api/oauth/token", data={
                "grant_type": _DEVICE_GRANT, "client_id": portal.CLIENT_ID, "device_code": flow.device_code})
    except httpx.HTTPError as exc:
        raise CloudAgentsError(f"Could not reach Nous Portal: {exc}", 502, "portal_unreachable") from None


@contextmanager
def _still_open(flow_id: str) -> Iterator[bool]:
    """Whether *flow_id* was not cancelled, held so no cancel lands until the block ends."""
    with _flows.lock:
        yield flow_id in _flows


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
    account = accounts.save_added({
        "id": accounts.account_key(sub, org["id"]), "userId": sub, "label": label, "org": org,
        "portal": flow.portal, "accessToken": access, "refreshToken": token.get("refresh_token"),
        "scope": token.get("scope"), "expiresAt": time.time() + float(token.get("expires_in") or 900)},
        admit=lambda: _still_open(flow.id))
    if account is None:  # cancelled while the approval was being redeemed
        return {"status": "cancelled"}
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
    most per interval. A settled answer is kept and served again to a retried poll."""
    flow = _get(flow_id)
    if flow.result is not None:
        return flow.result
    now = time.monotonic()
    if now >= flow.deadline:
        result: Optional[dict] = {"status": "expired"}
    elif now < flow.next_poll:
        return {"status": "pending"}
    else:
        _put(replace(flow, next_poll=now + flow.interval))
        result = _answer(_get(flow_id), _ask(flow), is_self)
    if result is None:
        return {"status": "pending"}
    settled = replace(flow, result=result)
    if not _flows.replace(flow_id, settled, deadline=min(flow.deadline, time.monotonic() + SETTLED_KEEP_S)):
        raise _unknown()  # cancelled meanwhile
    return result
