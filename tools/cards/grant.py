"""The Agent Grant card: an agent asks to use one of the person's connected accounts.

The agent knows the app, what it asked for and an opaque request id. Which accounts exist is never in the
card: a signed-in Desktop reads them from the Portal with the person's own login, and every other surface
opens the Portal page behind ``link``.
"""

from __future__ import annotations

from typing import Literal

from tools.cards.model import CardAction, CardFact, CardLink, CardModel, CardView, card_type

Permission = Literal["read", "write", "delete", "watch"]


class GrantData(CardModel):
    request_id: str
    connector: str
    app: str  # the connector's display name
    permissions: list[Permission]
    # The agent's own words for why it asks.
    reason: str | None = None
    approve_url: str


def access_label(permissions: list[Permission]) -> str:
    changes = [p for p in ("read", "write", "delete") if p in permissions]
    level = "Full" if len(changes) == 3 else " + ".join(p.title() for p in changes)
    return f"{level} + Watch" if "watch" in permissions else level


def _view(data: GrantData) -> CardView:
    return CardView(
        title=f"Let this agent use your {data.app}?",
        detail=data.reason,
        facts=[CardFact(label="Access", value=access_label(data.permissions))],
        actions=[CardAction(id="allow", label="Allow", role="primary"),
                 CardAction(id="not_now", label="Not now", role="decline")],
        link=CardLink(label="Review in Nous Portal", url=data.approve_url),
    )


GRANT = card_type("grant", data=GrantData, view=_view)
