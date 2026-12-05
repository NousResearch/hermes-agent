"""Hermes Cloud agents for the account this install is signed in to Nous Portal with.

Native Desktop lists them through its own portal browser session (``electron/main.ts``
``discoverCloudAgents``). A browser tab on the Webapp has no such session, and Desktop's
"provider" account is this install's own model-provider sign-in (client ``hermes-cli``), so the
gateway asks the portal with that sign-in instead (``/api/cloud/agents*``,
``hermes_cli/web_routers/status.py``): list (``GET /api/agents``, plus the 409 team picker), one
agent, eligibility, create, start, and the RFC 8693 exchange that mints the agent-audience token
Desktop connects to a machine with.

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

from hermes_cli.auth import AuthError, get_provider_auth_state, resolve_nous_access_token
from hermes_cli.auth_nous import _nous_portal_base_url

_TIMEOUT_S = 15.0
# The portal provisions the machine before it answers a create.
_CREATE_TIMEOUT_S = 150.0
_CLIENT_ID = "hermes-cli"
_AGENT_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_IDEMPOTENCY_KEY = re.compile(r"[\x21-\x7e]{1,255}")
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
class CreateRequest:
    """A validated ``POST /api/cloud/agents``: only what the portal's create takes."""
    name: str
    idempotency_key: str
    size: Optional[str] = None
    model: Optional[str] = None


@dataclass(frozen=True)
class _Session:
    token: str
    portal: str


def _signin_required(message: str) -> CloudAgentsError:
    return CloudAgentsError(message, PORTAL_SIGNIN_STATUS, "portal_signin_required")


def _session() -> _Session:
    try:
        token = resolve_nous_access_token()
    except AuthError as exc:
        raise _signin_required(f"Sign in to Nous Portal first ({exc}).") from None
    return _Session(token, _nous_portal_base_url(get_provider_auth_state("nous") or {}))


def checked_agent_id(agent_id: str) -> str:
    """The id, or a 400 before any URL is built from it."""
    if not _AGENT_ID.fullmatch(agent_id):
        raise CloudAgentsError("Not a Hermes Cloud agent id.", 400, "invalid_agent_id")
    return agent_id


def checked_idempotency_key(key: Optional[str]) -> str:
    if key is None or not _IDEMPOTENCY_KEY.fullmatch(key):
        raise CloudAgentsError("Creating a machine needs an Idempotency-Key header.", 400,
                               "idempotency_key_required")
    return key


def _send(session: _Session, method: str, path: str, *, timeout: float = _TIMEOUT_S,
          headers: Optional[dict[str, str]] = None, **kwargs: Any) -> httpx.Response:
    try:
        with httpx.Client(timeout=timeout) as client:
            return client.request(method, f"{session.portal}{path}",
                                  headers={"Authorization": f"Bearer {session.token}", **(headers or {})},
                                  **kwargs)
    except httpx.HTTPError as exc:
        raise CloudAgentsError(f"Could not reach Nous Portal: {exc}", 502, "portal_unreachable") from None


def _json(response: httpx.Response) -> dict[str, Any]:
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


def _portal_message(response: httpx.Response, body: dict[str, Any]) -> str:
    for key in ("message", "error_description"):
        if isinstance(body.get(key), str) and body[key]:
            return body[key]
    return f"Nous Portal answered {response.status_code}."


def _raise_for_status(response: httpx.Response, body: dict[str, Any]) -> None:
    status = response.status_code
    if status < 400:
        return
    if status == 401:
        raise _signin_required("Your Nous Portal sign-in has expired. Sign in again.")
    code = body.get("error")
    if status in _PASSTHROUGH_STATUSES and isinstance(code, str) and code:
        raise CloudAgentsError(_portal_message(response, body), status, code, _refusal_extra(response, body))
    raise CloudAgentsError(f"Nous Portal answered {status}.", 502, "portal_error")


def _call(session: _Session, method: str, path: str, **kwargs: Any) -> tuple[httpx.Response, dict[str, Any]]:
    response = _send(session, method, path, **kwargs)
    body = _json(response)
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


def _account(token: str) -> dict[str, Any]:
    """Who the token belongs to, read from its own payload (our own token: nothing to verify)."""
    segments = token.split(".")
    try:
        claims = json.loads(base64.urlsafe_b64decode(segments[1] + "=" * (-len(segments[1]) % 4)))
    except (IndexError, ValueError, binascii.Error):
        claims = {}
    claims = claims if isinstance(claims, dict) else {}
    label = next((claims[k] for k in ("email", "name") if isinstance(claims.get(k), str) and claims[k]), None)
    return {"userId": _text(claims, "sub", None), "label": label}


def discover(org: Optional[str] = None) -> dict[str, Any]:
    """``{agents, org, account}``, or ``{needsOrgSelection: True, orgs}`` for a multi-team account."""
    session = _session()
    response = _send(session, "GET", "/api/agents", params={"org": org} if org else None)
    body = _json(response)
    if response.status_code == 409 and body.get("error") == "org_selection_required":
        return {"needsOrgSelection": True, "orgs": [o for o in map(_org, body.get("orgs") or []) if o]}
    _raise_for_status(response, body)
    agents = [a for a in body.get("agents") or [] if isinstance(a, dict) and isinstance(a.get("id"), str)]
    return {"agents": [_agent(a) for a in agents], "org": _org(body.get("org")),
            "account": _account(session.token)}


def mint_agent_token(agent_id: str) -> dict[str, Any]:
    """RFC 8693 exchange of the install's portal token for one agent's audience."""
    agent_id = checked_agent_id(agent_id)
    session = _session()
    response = _send(session, "POST", "/api/oauth/token", data={
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange", "client_id": _CLIENT_ID,
        "subject_token": session.token,
        "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
        "audience": f"agent:{agent_id}"})
    body = _json(response)
    refusal = _EXCHANGE_REFUSALS.get(body.get("error")) if response.status_code >= 400 else None
    if refusal:
        raise CloudAgentsError(_portal_message(response, body), *refusal)
    _raise_for_status(response, body)
    if not isinstance(body.get("access_token"), str):
        raise CloudAgentsError("Nous Portal answered without a token.", 502, "portal_error")
    return {"access_token": body["access_token"], "expires_in": body.get("expires_in"),
            "scope": _text(body, "scope", ""), "token_type": "Bearer"}


def eligibility() -> dict[str, Any]:
    _response, body = _call(_session(), "GET", "/api/agents/eligibility")
    if not isinstance(body.get("eligibility"), dict):
        raise CloudAgentsError("Nous Portal answered without eligibility.", 502, "portal_error")
    return {"eligibility": body["eligibility"]}


def get_agent(agent_id: str) -> dict[str, Any]:
    agent_id = checked_agent_id(agent_id)
    _response, body = _call(_session(), "GET", f"/api/agents/{agent_id}")
    return {"agent": _agent_detail(body)}


def create_agent(request: CreateRequest) -> dict[str, Any]:
    """``{agent, location}``: the portal answers 202 once the machine is provisioned."""
    payload = {k: v for k, v in (("name", request.name), ("size", request.size), ("model", request.model)) if v}
    response, body = _call(_session(), "POST", "/api/agents", json=payload, timeout=_CREATE_TIMEOUT_S,
                           headers={"Idempotency-Key": request.idempotency_key})
    return {"agent": _agent_detail(body), "location": response.headers.get("Location")}


def start_agent(agent_id: str) -> tuple[int, dict[str, Any]]:
    """The portal's status (200 running, 202 still starting) and ``{agent}``."""
    agent_id = checked_agent_id(agent_id)
    response, body = _call(_session(), "POST", f"/api/agents/{agent_id}/start")
    return response.status_code, {"agent": _agent_detail(body)}
