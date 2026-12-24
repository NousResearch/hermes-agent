"""The ``card`` request and the ``card.update`` event, for every type in ``tools.cards.catalog``.

``card`` on the wire is a union tagged by ``type``, built from the registered definitions, so the
TypeScript side gets each type's data without a line here. A client that does not know a type draws
``view``.
"""

from __future__ import annotations

from functools import reduce
from operator import or_
from typing import Annotated, Any, Literal

from pydantic import Field, create_model

from tools.cards.catalog import CARDS
from tools.cards.model import CardAnswer, CardDefinition, CardState, CardView

from .base import Payload, Result
from .registry import event, server_request
from .server_requests import ServerRequestParams


def _tagged(definition: CardDefinition[Any]) -> Any:
    name = "".join(part.capitalize() for part in definition.type.split("_"))
    return create_model(f"{name}Card", __base__=Payload, type=(Literal[definition.type], ...),  # ty: ignore[invalid-type-form]  # built at run time
                        data=(definition.data, ...))


_cards = reduce(or_, (_tagged(definition) for definition in CARDS.values()))
AnyCard: Any = Annotated[_cards, Field(discriminator="type")]  # ty: ignore[invalid-type-form]  # built at run time


class CardUpdatePayload(Payload):
    """The card as it stands at ``rev``; a client drops a frame whose ``rev`` is not higher than the one it holds."""

    card_id: str
    rev: int
    state: CardState
    deadline_at: float
    # The model's id for the call that opened the card.
    tool_call_id: str | None = None
    # One line for the transcript once the card has settled.
    outcome: str | None = None
    view: CardView
    card: AnyCard


class CardRequestParams(CardUpdatePayload, ServerRequestParams):
    """A card that can be answered now. A later request for the same ``card_id`` replaces it."""


class CardAnswerResult(CardAnswer, Result):
    pass


server_request("card", params=CardRequestParams, result=CardAnswerResult,
               doc="A chat card waits for the person: answer with one of its actions, or a null action when they moved on.")
event("card.update", CardUpdatePayload, doc="A card changed or settled; sent to every client attached to the session.")
