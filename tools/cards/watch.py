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
    app: str
    account: str
    what: str
    elsewhere: WatchedElsewhere | None = None


def _view(data: WatchData) -> CardView:
    facts = [CardFact(label="Watches for", value=data.what), CardFact(label="Account", value=data.account)]
    if (other := data.elsewhere) is None:
        return CardView(
            title=f"Let this agent watch your {data.app}?",
            detail="It wakes up in this conversation when something arrives.",
            facts=facts,
            actions=[CardAction(id=START, label="Watch", role="primary"),
                     CardAction(id="not_now", label="Not now", role="decline")])
    return CardView(
        title=f"Already watched by {other.agent}",
        detail=None if other.movable else f"{other.agent} goes on watching until you tell it to stop.",
        facts=facts,
        actions=[CardAction(id=START, label="Move here" if other.movable else "Watch here too", role="primary"),
                 CardAction(id="keep", label="Keep there", role="decline")])


WATCH = card_type("watch", data=WatchData, view=_view)
