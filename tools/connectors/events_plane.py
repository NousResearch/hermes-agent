"""The events service's address, and the subscriptions this agent has there.

A watch at the Portal decides whether an app's events may reach the agent; a subscription here decides which of them
do, with a rule. Both are made with the agent's own Portal login.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from typing import Any

import requests

from hermes_cli.auth_constants import _decode_jwt_claims
from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, ToolGatewayError, parse_gateway_error
from tools.connectors.portal.client import Transport
from tools.managed_gateway_auth import build_vendor_gateway_url, note_gateway_status, read_nous_access_token
from tools.managed_gateway_identity import connector_headers, log_connector_outcome, response_request_id

_TIMEOUT_SECONDS = 15.0
_SUBSCRIPTION_IDS = uuid.UUID("5b0f6a0e-5f4c-4a53-9a43-0d6d6b1a7c1e")


def events_origin() -> str:
    """``EVENTS_GATEWAY_URL`` names another one."""
    return build_vendor_gateway_url("events")


def connect_url() -> str:
    return f"ws{events_origin().removeprefix('http')}/v1/events/connect"


def agent_id_of(token: str | None) -> str | None:
    """The agent a Portal login belongs to. Only the service can verify it; here it says whose inbox to use."""
    claim = _decode_jwt_claims(token).get("agent_id")
    return claim if isinstance(claim, str) and claim else None


def subscription_id_of(watch_id: str) -> str:
    """The same for the same watch, so that asking twice makes one subscription."""
    return str(uuid.uuid5(_SUBSCRIPTION_IDS, watch_id))


class EventsPlaneClient:
    def __init__(self, *, transport: Transport | None = None, origin: Callable[[], str] = events_origin,
                 read_token: Callable[[], str | None] = read_nous_access_token):
        self._transport = transport or requests
        self._origin, self._read_token = origin, read_token

    def subscribe(self, subscription_id: str, wanted: Mapping[str, Any]) -> None:
        """Create the subscription, or change it to *wanted*."""
        path = f"/v1/events/subscriptions/{subscription_id}"
        try:
            self._request("PUT", path, dict(wanted))
        except ToolGatewayError as exc:
            if exc.code != "changed":
                raise
            # It exists, perhaps stopped. An edit has to name the revision it replaces.
            self._request("PUT", path, {**wanted, "revision": self._revision_of(subscription_id, wanted["profile"])})

    def _revision_of(self, subscription_id: str, profile: str) -> int:
        response = self._request("GET", f"/v1/events/subscriptions?profile={profile}")
        try:
            return next(int(known["revision"]) for known in response.json()["subscriptions"]
                        if known["subscriptionId"] == subscription_id)
        except (KeyError, StopIteration, TypeError, ValueError) as exc:
            raise ToolGatewayError("events service did not list the subscription", code="INVALID_RESPONSE",
                                   status=response.status_code, retryable=True) from exc

    def unsubscribe(self, subscription_id: str) -> None:
        try:
            self._request("DELETE", f"/v1/events/subscriptions/{subscription_id}")
        except GatewayUnavailable:
            pass  # not there: nothing to stop

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        token = self._read_token()
        if not token:
            raise GatewayAuthError("events service authorization required", code="NO_TOKEN", status=401)
        headers = {"Accept": "application/json", **connector_headers(), "Authorization": f"Bearer {token}"}
        try:
            response = self._transport.request(method, f"{self._origin()}{path}", headers=headers, json=body,
                                               timeout=_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            log_connector_outcome("events.subscriptions", None, code="TRANSPORT_ERROR")
            raise ToolGatewayError("events service unreachable", code="TRANSPORT_ERROR", retryable=True) from exc
        if 200 <= response.status_code < 300:
            return response
        note_gateway_status(headers, response.status_code)
        error = parse_gateway_error(response.status_code, _json_or_none(response), response.headers)
        log_connector_outcome("events.subscriptions", response.status_code, code=error.code,
                              request_id=response_request_id(response))
        raise error


def _json_or_none(response: Any) -> Any:
    try:
        return response.json()
    except ValueError:
        return None
