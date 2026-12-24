"""``manage_connections`` action ``request_access``: ask the person to let this agent use one of their accounts.

The Portal owns the request and its answer. This side creates it, shows the Agent Grant card and reads the
status until it settles, so an answer on the card only says when to look: nothing here can approve a request.
Accounts are never named to the agent, before or after.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from tools.cards.grant import GRANT, GrantData, Permission
from tools.cards.model import CardAnswer, CardState
from tools.cards.run import Card, CardChannel, run_card
from tools.connectors.effects import forget_accounts
from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, RateLimited, ToolGatewayError
from tools.connectors.portal.client import PortalConnectorClient
from tools.context import is_interrupted
from tools.managed_gateway_identity import calling_profile
from tools.registry import tool_error
from tools.tool_labels import app_title

logger = logging.getLogger(__name__)

PERMISSIONS: tuple[Permission, ...] = ("read", "write", "delete", "watch")
MAX_REASON_CHARS = 200
WAIT_SECONDS = 600.0
POLL_SECONDS = 3.0

_NOT_AVAILABLE = "This Nous Portal cannot take access requests yet. Tell the user; do not retry."
_ASKED_TOO_SOON = ("The user said not now a few minutes ago, or has too many of these requests waiting. "
                   "Do not ask again unless they bring it up.")

_NOTES = {
    CardState.done: "The user allowed it. Retry the call that was refused.",
    CardState.declined: "The user said not now. Do not ask again unless they bring it up.",
    CardState.dismissed: ("The user closed the card, or sent a message instead of answering. Read the message if there is "
                          "one. A yes there does not give access: they must choose on the card or the page it links to."),
    CardState.expired: "Nobody answered in time. Do not ask again unless the user brings it up.",
    CardState.withdrawn: "The turn was stopped before the user answered.",
}
_STILL_OPEN = ("Nobody answered yet, and the link still works. Put approve_url in your reply: if they allow it, your next "
               "call has access. Do not ask again unless the user brings it up.")


def request_access(connector: str, permissions: list[Permission], reason: str | None, *,
                   channel: CardChannel | None, tool_call_id: str | None = None,
                   client: PortalConnectorClient | None = None, poll_seconds: float = POLL_SECONDS) -> str:
    client = client or PortalConnectorClient()
    reason = " ".join((reason or "").split())[:MAX_REASON_CHARS] or None
    try:
        request = client.request_grant(connector, profile=calling_profile(),
                                       permissions={p: p in permissions for p in PERMISSIONS}, reason=reason)
    except GatewayUnavailable:
        return tool_error(_NOT_AVAILABLE)
    except RateLimited:
        return tool_error(_ASKED_TOO_SOON)
    except ToolGatewayError as exc:
        # The Portal's own words stay out of the result: they could name an account.
        logger.warning("access request for %s was not created: %s (HTTP %s)", connector, type(exc).__name__, exc.status)
        return tool_error("The access request could not be sent. Tell the user; try again only if they ask.")
    try:
        if channel is None:
            return _link_result(request.approve_url)
        asked = _AskedOnPortal(client, request.request_id)
        data = GrantData(request_id=request.request_id, connector=connector, app=app_title(connector), permissions=permissions,
                         reason=reason, approve_url=request.approve_url)
        card = run_card(Card(GRANT, data, timeout_seconds=WAIT_SECONDS, tool_call_id=tool_call_id), channel,
                        on_answer=asked.look_now, observe=asked.look, on_decline=asked.withdraw, tick_seconds=poll_seconds)
    finally:
        # The next call may run as an account just allowed, also when nobody waited for the answer.
        forget_accounts([connector])
    if card.state is CardState.withdrawn and not is_interrupted():
        return _link_result(request.approve_url)  # the card reached nobody; the request still stands
    if card.state is CardState.expired and asked.status != "expired" and request.expires_at > datetime.now(UTC):
        return json.dumps({"status": "pending", "approve_url": request.approve_url, "note": _STILL_OPEN})
    return json.dumps({"status": "approved" if card.state is CardState.done else card.state.value, "note": _NOTES[card.state]})


def _link_result(approve_url: str) -> str:
    return json.dumps({"status": "pending", "approve_url": approve_url, "note": (
        "Show the user approve_url; they open it and choose. Ask them to tell you when they are done, "
        "then retry the call.")})


class _AskedOnPortal:
    """One request on the Portal. What the Portal says is how the card ends, whatever was pressed on it."""

    def __init__(self, client: PortalConnectorClient, request_id: str):
        self._client, self._request_id = client, request_id
        self.status = "pending"

    def look(self, card: Card[GrantData]) -> None:
        try:
            status = self._client.grant_status(self._request_id).status
        except (GatewayAuthError, GatewayUnavailable) as exc:
            logger.warning("access request %s cannot be read: %s", self._request_id, type(exc).__name__)
            card.change(state=CardState.withdrawn)
        except ToolGatewayError as exc:
            logger.info("access request %s: status read failed (HTTP %s)", self._request_id, exc.status)
        else:
            self._settle(card, status)

    def look_now(self, card: Card[GrantData], _answer: CardAnswer) -> None:
        """The card said Allow. A signed-in Desktop approved on the Portal before it answered; anyone else has
        changed nothing, and the card goes back to waiting."""
        self.look(card)
        if not card.settled:
            card.change(state=CardState.open)

    def withdraw(self, card: Card[GrantData]) -> None:
        """The person said not now, so the link must stop working. An approval they gave before that stands."""
        for ask in (self._client.withdraw_grant, self._client.withdraw_grant, self._client.grant_status):
            try:
                self._settle(card, ask(self._request_id).status)
                return
            except ToolGatewayError as exc:
                # A lost reply is asked for again. A Portal from before this route keeps the link until it expires.
                logger.warning("access request %s was not withdrawn: %s (HTTP %s)", self._request_id, type(exc).__name__, exc.status)

    def _settle(self, card: Card[GrantData], status: str) -> None:
        self.status = status
        match status:
            case "approved":
                card.change(state=CardState.done, outcome=f"{card.data.app}: access allowed")
            case "denied":
                card.change(state=CardState.declined, outcome=f"{card.data.app}: access not allowed")
            case "expired":
                card.change(state=CardState.expired)


def permissions_from(raw: Any) -> tuple[list[Permission], str | None]:
    """The ``permissions`` argument, or what is wrong with it."""
    names = raw if isinstance(raw, list) else [raw] if raw else ["read"]
    if not set(map(str, names)) <= set(PERMISSIONS):
        return [], f"'permissions' takes any of {', '.join(PERMISSIONS)}."
    # An event carries what it is about, so watch needs read.
    return [p for p in PERMISSIONS if p in names or (p == "read" and "watch" in names)], None
