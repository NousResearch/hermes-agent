"""Nous Portal's agent API, called with one account's bearer (:class:`Session`).

List (``GET /api/agents``, plus the 409 team picker), read one, start, create (with the
eligibility check before it), and the
RFC 8693 exchange that mints the agent-audience token (a "machine pass") a client connects with.

Portal refusals keep the portal's status and its ``error`` string as ``code`` (402 keeps
``minBalanceUsd``, 429/503 ``retryAfterSeconds``); an unreachable portal is 502
``portal_unreachable``, any other failure 502 ``portal_error``. Tokens never enter a message or a
log line.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import dataclass
from typing import Any, Optional

import httpx

_TIMEOUT_S = 15.0
CLIENT_ID = "hermes-cli"
_AGENT_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_PASSTHROUGH_STATUSES = frozenset({400, 402, 403, 404, 409, 422, 429, 503})
# Exchange refusals by OAuth ``error``: (status, code). A portal without the hermes-cli exchange
# answers ``unauthorized_client``; Desktop then offers its own sign-in to connect.
_EXCHANGE_REFUSALS = {"unauthorized_client": (409, "exchange_unsupported"),
                      "invalid_target": (404, "invalid_target"),
                      "invalid_grant": (403, "invalid_grant")}


# "Not signed in to Nous Portal" is a state of this install, not of the caller's dashboard session:
# 409, never 401. Every dashboard client reads a 401 (and the Webapp's AuthWidget a 403) as its own
# session being refused, so a 401 here would send a no-auth Webapp user to the Webapp sign-in page
# instead of telling them to sign in to Nous Portal.
PORTAL_SIGNIN_STATUS = 409


class CloudAgentsError(RuntimeError):
    def __init__(self, message: str, status: int, code: str, extra: Optional[dict[str, Any]] = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.extra = extra or {}

    def detail(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), **self.extra}


@dataclass(frozen=True)
class Session:
    """One account's portal bearer and the portal it was issued by. *grant* names the login grant
    the bearer belongs to (who signed in, when, and the scopes granted): a refresh rotates the token
    but keeps the grant; a new sign-in, or a refresh granted a new scope, changes it."""
    token: str
    portal: str
    grant: str = ""


def signin_required(message: str) -> CloudAgentsError:
    return CloudAgentsError(message, PORTAL_SIGNIN_STATUS, "portal_signin_required")


def checked_agent_id(agent_id: str) -> str:
    """The id, or a 400 before any URL is built from it."""
    if not _AGENT_ID.fullmatch(agent_id):
        raise CloudAgentsError("Not a Hermes Cloud agent id.", 400, "invalid_agent_id")
    return agent_id


def _send(session: Session, method: str, path: str, headers: Optional[dict[str, str]] = None,
          **kwargs: Any) -> httpx.Response:
    try:
        with httpx.Client(timeout=_TIMEOUT_S) as client:
            return client.request(method, f"{session.portal}{path}",
                                  headers={**(headers or {}), "Authorization": f"Bearer {session.token}"}, **kwargs)
    except httpx.HTTPError as exc:
        raise CloudAgentsError(f"Could not reach Nous Portal: {exc}", 502, "portal_unreachable") from None


def json_body(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _retry_after(response: httpx.Response, body: dict[str, Any]) -> Optional[int]:
    if isinstance(body.get("retryAfterSeconds"), (int, float)):
        return int(body["retryAfterSeconds"])
    header = response.headers.get("Retry-After", "")
    return int(header) if header.isdigit() else None


def _refusal_extra(response: httpx.Response, body: dict[str, Any]) -> dict[str, Any]:
    if response.status_code == 402 and isinstance(body.get("minBalanceUsd"), (int, float)):
        return {"minBalanceUsd": body["minBalanceUsd"]}
    if response.status_code in (429, 503) and (seconds := _retry_after(response, body)) is not None:
        return {"retryAfterSeconds": seconds}
    return {}


def portal_message(response: httpx.Response, body: dict[str, Any]) -> str:
    for key in ("message", "error_description"):
        if isinstance(body.get(key), str) and body[key]:
            return body[key]
    return f"Nous Portal answered {response.status_code}."


def _raise_for_status(response: httpx.Response, body: dict[str, Any]) -> None:
    status = response.status_code
    if status < 400:
        return
    if status == 401:
        raise signin_required("Your Nous Portal sign-in has expired. Sign in again.")
    code = body.get("error")
    if status == 403 and not code and "insufficient_scope" in response.headers.get("www-authenticate", ""):
        code = "insufficient_scope"  # RFC 6750 §3: the refusal may name itself only in the header
    if status in _PASSTHROUGH_STATUSES and isinstance(code, str) and code:
        raise CloudAgentsError(portal_message(response, body), status, code, _refusal_extra(response, body))
    raise CloudAgentsError(f"Nous Portal answered {status}.", 502, "portal_error")


def _call(session: Session, method: str, path: str, **kwargs: Any) -> tuple[httpx.Response, dict[str, Any]]:
    response = _send(session, method, path, **kwargs)
    body = json_body(response)
    _raise_for_status(response, body)
    return response, body


def _text(raw: dict[str, Any], key: str, fallback: Any) -> Any:
    return raw[key] if isinstance(raw.get(key), str) else fallback


def _org(raw: Any) -> Optional[dict[str, Any]]:
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
        return None
    return {"id": raw["id"], "slug": _text(raw, "slug", None), "name": _text(raw, "name", raw["id"]),
            "isPersonal": bool(raw.get("isPersonal")), "role": raw.get("role") or "MEMBER"}


def _agent(raw: dict[str, Any]) -> dict[str, Any]:
    sleeping = raw.get("isSleeping")
    return {"id": raw["id"], "name": _text(raw, "name", raw["id"]), "status": _text(raw, "status", "unknown"),
            "dashboardUrl": _text(raw, "dashboardUrl", None),
            "dashboardGatewayState": _text(raw, "dashboardGatewayState", "unknown"),
            "isSleeping": sleeping if isinstance(sleeping, bool) else None,
            "health": _text(raw, "health", "UNKNOWN")}


def _agent_detail(body: dict[str, Any]) -> dict[str, Any]:
    raw = body.get("agent")
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
        raise CloudAgentsError("Nous Portal answered without the agent.", 502, "portal_error")
    return {**_agent(raw), "lastError": _text(raw, "lastError", None),
            "statusChangedAt": _text(raw, "statusChangedAt", None)}


def token_claims(token: str) -> dict[str, Any]:
    """The token's own payload, unverified (our own token: nothing to verify)."""
    segments = token.split(".")
    try:
        claims = json.loads(base64.urlsafe_b64decode(segments[1] + "=" * (-len(segments[1]) % 4)))
    except (IndexError, ValueError, binascii.Error):
        claims = {}
    return claims if isinstance(claims, dict) else {}


def _account(token: str) -> dict[str, Any]:
    claims = token_claims(token)
    label = next((claims[k] for k in ("email", "name") if isinstance(claims.get(k), str) and claims[k]), None)
    return {"userId": _text(claims, "sub", None), "label": label}


def discover(session: Session, org: Optional[str] = None) -> dict[str, Any]:
    """``{agents, org, account}``, or ``{needsOrgSelection: True, orgs}`` for a multi-team account."""
    response = _send(session, "GET", "/api/agents", params={"org": org} if org else None)
    body = json_body(response)
    if response.status_code == 409 and body.get("error") == "org_selection_required":
        return {"needsOrgSelection": True, "orgs": [o for o in map(_org, body.get("orgs") or []) if o]}
    _raise_for_status(response, body)
    # The listing decides which saved machines are gone, so a partial one is refused, not trimmed.
    agents = body.get("agents")
    if not isinstance(agents, list) or not all(
        isinstance(a, dict) and isinstance(a.get("id"), str) and a["id"].strip() for a in agents
    ):
        raise CloudAgentsError("Nous Portal answered without a complete machine list.", 502, "portal_error")
    return {"agents": [_agent(a) for a in agents], "org": _org(body.get("org")),
            "account": _account(session.token)}


def mint_agent_token(session: Session, agent_id: str, actor_token: str = "") -> dict[str, Any]:
    """RFC 8693 exchange of the account's portal token for one agent's audience. *actor_token* (the
    viewer's Portal sign-in to this Cloud machine's Webapp) names who a Cloud machine acts for: the
    portal mints a Cloud machine's own session a pass only for its owner, signed in."""
    agent_id = checked_agent_id(agent_id)
    data = {
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange", "client_id": CLIENT_ID,
        "subject_token": session.token,
        "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
        "audience": f"agent:{agent_id}"}
    if actor_token:
        data.update(actor_token=actor_token, actor_token_type="urn:ietf:params:oauth:token-type:access_token")
    response = _send(session, "POST", "/api/oauth/token", data=data)
    body = json_body(response)
    refusal = _EXCHANGE_REFUSALS.get(body.get("error")) if response.status_code >= 400 else None
    if refusal:
        raise CloudAgentsError(portal_message(response, body), *refusal)
    _raise_for_status(response, body)
    if not isinstance(body.get("access_token"), str):
        raise CloudAgentsError("Nous Portal answered without a token.", 502, "portal_error")
    return {"access_token": body["access_token"], "expires_in": body.get("expires_in"),
            "scope": _text(body, "scope", ""), "token_type": "Bearer"}


def start_agent(session: Session, agent_id: str) -> tuple[int, dict[str, Any]]:
    """The portal's status (200 running, 202 still starting) and ``{agent}``."""
    agent_id = checked_agent_id(agent_id)
    response, body = _call(session, "POST", f"/api/agents/{agent_id}/start")
    return response.status_code, {"agent": _agent_detail(body)}


def get_agent(session: Session, agent_id: str) -> dict[str, Any]:
    """One agent as ``GET /api/agents/{id}`` answers it (404 ``agent_not_found`` once it is gone)."""
    return _agent_detail(_call(session, "GET", f"/api/agents/{checked_agent_id(agent_id)}")[1])


def eligibility(session: Session) -> dict[str, Any]:
    """``GET /api/agents/eligibility``'s ``{eligibility}``: ``canCreate``, ``blockedReason``,
    ``minBalanceUsd``, ``options``."""
    found = _call(session, "GET", "/api/agents/eligibility")[1].get("eligibility")
    if not isinstance(found, dict):
        raise CloudAgentsError("Nous Portal answered without the eligibility check.", 502, "portal_error")
    return found


def create_agent(session: Session, name: str, idempotency_key: str) -> dict[str, Any]:
    """``POST /api/agents`` with the portal's default size, model and region. A retry of one create
    sends the same *idempotency_key*, so it never makes a second agent."""
    _, body = _call(session, "POST", "/api/agents", json={"name": name},
                    headers={"Idempotency-Key": idempotency_key})
    return _agent_detail(body)
