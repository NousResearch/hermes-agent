"""The Watch card: an agent asks to be woken when something happens in one of the person's apps.

A press starts the watch, so unlike the Agent Grant card it has no page to answer on.
"""

from __future__ import annotations

from tools.cards.model import CardAction, CardFact, CardModel, CardView, card_type

START = "start"


class WatchedElsewhere(CardModel):
    """Another agent of the person that already watches the same thing. ``movable`` when this Hermes can end that watch:
    it is one of its own profiles. An agent on another machine only ends its own."""

    agent: str
    movable: bool


class WatchData(CardModel):
    connector: str
    app: str
    account: str
    what: str
    elsewhere: WatchedElsewhere | None = None


def _view(data: WatchData) -> CardView:
    other = data.elsewhere
    facts = [CardFact(label="Account", value=data.account)]
    if other is not None:
        facts.append(CardFact(label="Status", value=f"Already on {other.agent}"))
    start = "Watch" if other is None else "Move here" if other.movable else "Watch here too"
    return CardView(
        title=f"Watch {data.app}",
        detail=data.what,
        facts=facts,
        actions=[CardAction(id=START, label=start, role="primary"),
                 CardAction(id="not_now", label="Not now", role="decline")])


WATCH = card_type("watch", data=WatchData, view=_view)
