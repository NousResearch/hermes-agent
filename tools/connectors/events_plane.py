"""The events service: its address, what its refusals mean, and the one question Hermes asks it."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, Literal

import requests

from agent.retry_utils import parse_retry_after_seconds
from hermes_cli.auth_constants import _decode_jwt_claims
from hermes_cli.urllib_security import require_tls_or_loopback
from tools.connectors.gateway.errors import parse_gateway_error
from tools.managed_gateway_auth import build_vendor_gateway_url
from tools.managed_gateway_identity import connector_headers, log_connector_outcome

_TIMEOUT_SECONDS = 15.0


class EventsRefused(Exception):
    """No answer from the service. ``login``: this token is not accepted. ``revoked``: the agent lost its access.
    ``not_an_agent``: the login names none. ``later``: ask again, not before ``retry_after`` seconds."""

    def __init__(self, kind: Literal["login", "revoked", "not_an_agent", "later"], retry_after: float = 0.0):
        super().__init__(kind)
        self.kind, self.retry_after = kind, retry_after


def events_origin() -> str:
    """``EVENTS_GATEWAY_URL`` names another one, as ``https://`` or ``wss://``."""
    return re.sub("^ws", "http", build_vendor_gateway_url("events"))


def connect_url() -> str:
    return f"ws{events_origin().removeprefix('http')}/v1/events/connect"


def agent_id_of(token: str | None) -> str | None:
    """The agent a Portal login belongs to. Only the service can verify it; here it says whose inbox to use."""
    claim = _decode_jwt_claims(token).get("agent_id")
    return claim if isinstance(claim, str) and claim else None


def refusal_of(status: int, body: bytes | None, headers: Mapping[str, Any]) -> EventsRefused:
    if status == 401:
        return EventsRefused("login")
    try:
        parsed = json.loads(body or b"null")
    except ValueError:  # a proxy's page, which tells nothing about the agent
        parsed = None
    code = parse_gateway_error(status, parsed, headers).code
    if status == 403 and code == "revoked":
        return EventsRefused("revoked")
    if status == 403 and code == "not_an_agent":
        return EventsRefused("not_an_agent")
    return EventsRefused("later", parse_retry_after_seconds(headers) or 0.0)


def has_triggers(token: str) -> bool:
    """Whether the agent of *token* has a trigger, paused ones included. Raises :class:`EventsRefused`."""
    try:
        response = requests.get(
            require_tls_or_loopback(f"{events_origin()}/v1/events/triggers"), timeout=_TIMEOUT_SECONDS,
            headers={"Accept": "application/json", **connector_headers(), "Authorization": f"Bearer {token}"},
            allow_redirects=False)
    except (requests.RequestException, ValueError) as exc:
        log_connector_outcome("events.triggers", None, code=type(exc).__name__)
        raise EventsRefused("later") from exc
    status = response.status_code
    if status != 200:
        refusal = refusal_of(status, response.content, response.headers)
        log_connector_outcome("events.triggers", status, code=refusal.kind)
        raise refusal
    try:
        rows = response.json()["triggers"]
    except (KeyError, TypeError, ValueError):
        rows = None
    if not isinstance(rows, list):
        log_connector_outcome("events.triggers", status, code="INVALID_RESPONSE")
        raise EventsRefused("later")
    return bool(rows)
