"""``manage_connections`` action ``request_access``: ask the person to let this agent use one of their accounts.

The Portal owns the request and its answer. This side creates it, shows the Agent Grant card and reads the
status until it settles, so an answer on the card only says when to look: nothing here can approve a request.
Accounts are never named to the agent, before or after.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from tools.cards.grant import GRANT, GrantData, Permission
from tools.cards.model import CardAnswer, CardState
from tools.cards.run import Card, CardChannel, run_card
from tools.connectors.effects import forget_accounts
from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, RateLimited, ToolGatewayError
from tools.connectors.portal.client import PortalConnectorClient
from tools.managed_gateway_identity import calling_profile
from tools.registry import tool_error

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
    CardState.dismissed: "The user sent a message instead of answering. Read it before asking again.",
    CardState.expired: "Nobody answered in time. Do not ask again unless the user brings it up.",
    CardState.withdrawn: "The turn was stopped before the user answered.",
}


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
    if channel is None:
        return json.dumps({"status": "pending", "approve_url": request.approve_url, "note": (
            "Show the user approve_url; they open it and choose. Ask them to tell you when they are done, "
            "then retry the call.")})
    data = GrantData(request_id=request.request_id, connector=connector, app=app_title(connector), permissions=permissions, reason=reason,
                     approve_url=request.approve_url)
    try:
        card = run_card(Card(GRANT, data, timeout_seconds=WAIT_SECONDS, tool_call_id=tool_call_id), channel,
                        on_answer=_look_now(client), observe=lambda card: _look(client, card), tick_seconds=poll_seconds)
    finally:
        # The next call may run as an account just allowed, also when a stopped turn never read the answer.
        forget_accounts([connector])
    return json.dumps({"status": "approved" if card.state is CardState.done else card.state.value,
                       "note": _NOTES[card.state]})


def app_title(connector: str) -> str:
    return connector.replace("_", " ").replace("-", " ").title()


def _look_now(client: PortalConnectorClient) -> Callable[[Card[GrantData], CardAnswer], None]:
    """The card said Allow. A signed-in Desktop approved on the Portal before it answered; anyone else has
    changed nothing, and the card goes back to waiting."""

    def on_answer(card: Card[GrantData], _answer: CardAnswer) -> None:
        _look(client, card)
        if not card.settled:
            card.change(state=CardState.open)

    return on_answer


def _look(client: PortalConnectorClient, card: Card[GrantData]) -> None:
    try:
        status = client.grant_status(card.data.request_id).status
    except (GatewayAuthError, GatewayUnavailable) as exc:
        logger.warning("access request %s cannot be read: %s", card.data.request_id, type(exc).__name__)
        card.change(state=CardState.withdrawn)
        return
    except ToolGatewayError as exc:
        logger.info("access request %s: status read failed (HTTP %s)", card.data.request_id, exc.status)
        return
    match status:
        case "approved":
            card.change(state=CardState.done, outcome=f"{card.data.app}: access allowed")
        case "denied":
            card.change(state=CardState.declined, outcome=f"{card.data.app}: access not allowed")
        case "expired":
            card.change(state=CardState.expired)
        case "pending":
            pass


def permissions_from(raw: Any) -> tuple[list[Permission], str | None]:
    """The ``permissions`` argument, or what is wrong with it."""
    names = raw if isinstance(raw, list) else [raw] if raw else ["read"]
    if not set(map(str, names)) <= set(PERMISSIONS):
        return [], f"'permissions' takes any of {', '.join(PERMISSIONS)}."
    # An event carries what it is about, so watch needs read.
    return [p for p in PERMISSIONS if p in names or (p == "read" and "watch" in names)], None
