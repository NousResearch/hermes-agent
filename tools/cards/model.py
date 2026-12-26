"""What a chat card is: its data, how it reads, and what a person can answer.

A card type is one ``CardDefinition``: a Pydantic model for its data and a function from that data to a
``CardView``. Every surface can draw the view, so a new type needs no code in any client; a client may still
draw a type its own way from ``data``, whose TypeScript type is generated from the same model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CardModel(BaseModel):
    model_config = ConfigDict(extra="forbid", defer_build=True)


D = TypeVar("D", bound=CardModel)


class CardState(StrEnum):
    open = "open"
    working = "working"
    done = "done"
    declined = "declined"
    dismissed = "dismissed"
    expired = "expired"
    withdrawn = "withdrawn"


SETTLED_STATES = frozenset(CardState) - {CardState.open, CardState.working}


class CardFact(CardModel):
    label: str
    value: str


class CardField(CardModel):
    id: str
    label: str
    kind: Literal["text", "secret", "toggle", "select"]
    required: bool = False
    value: str | bool | None = None
    options: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _shows_no_secret(self) -> CardField:
        if self.kind == "secret" and self.value is not None:
            raise ValueError("a secret field is sent empty")
        return self


class CardAction(CardModel):
    id: str
    label: str
    role: Literal["primary", "secondary", "decline"]
    # What a press does, the same on every surface: "submit" sends the answer. "open_url" opens the card's link first,
    # because the person answers on that page, and then sends the answer so that the card looks there.
    kind: Literal["submit", "open_url"] = "submit"
    # The fields this action submits; None submits them all. A card with several rows answers one at a time.
    fields: list[str] | None = None


class CardLink(CardModel):
    label: str
    url: str


class CardView(CardModel):
    title: str
    detail: str | None = None
    facts: list[CardFact] = Field(default_factory=list)
    fields: list[CardField] = Field(default_factory=list)
    actions: list[CardAction] = Field(default_factory=list)
    link: CardLink | None = None

    @model_validator(mode="after")
    def _can_be_declined(self) -> CardView:
        roles = [action.role for action in self.actions]
        if self.actions and (roles.count("decline") != 1 or roles.count("primary") > 1):
            raise ValueError("a card with actions has exactly one decline and at most one primary")
        known = {field.id for field in self.fields}
        if any(not known.issuperset(action.fields or ()) for action in self.actions):
            raise ValueError("an action submits a field the card does not have")
        if self.link is None and any(action.kind == "open_url" for action in self.actions):
            raise ValueError("an action opens the card's link, and the card has none")
        return self


class CardAnswer(CardModel):
    rev: int
    action: str | None
    values: dict[str, str | bool] = Field(default_factory=dict, repr=False)


class InvalidAnswer(ValueError):
    pass


@dataclass(frozen=True)
class CardDefinition(Generic[D]):
    type: str
    data: type[D]
    view: Callable[[D], CardView]


CARDS: dict[str, CardDefinition[Any]] = {}


def card_type(name: str, *, data: type[D], view: Callable[[D], CardView]) -> CardDefinition[D]:
    if name in CARDS:
        raise RuntimeError(f"card type declared twice: {name}")
    definition = CardDefinition(name, data, view)
    CARDS[name] = definition
    return definition


def check_answer(view: CardView, rev: int, answer: CardAnswer) -> None:
    if answer.rev != rev:
        raise InvalidAnswer("the card changed after it was shown")
    if answer.action is None:
        return
    action = next((a for a in view.actions if a.id == answer.action), None)
    if action is None:
        raise InvalidAnswer(f"unknown action {answer.action!r}")
    fields = {f.id: f for f in view.fields if action.fields is None or f.id in action.fields}
    if unknown := sorted(set(answer.values) - set(fields)):
        raise InvalidAnswer(f"unknown fields {unknown}")
    for name, value in answer.values.items():
        field = fields[name]
        if isinstance(value, bool) != (field.kind == "toggle"):
            raise InvalidAnswer(f"field {name!r} has the wrong type")
        if field.kind == "select" and value not in field.options:
            raise InvalidAnswer(f"field {name!r} is not one of its options")
    if action.role != "decline" and (
            missing := [name for name, f in fields.items() if f.required and answer.values.get(name) in (None, "")]):
        raise InvalidAnswer(f"required fields are empty: {missing}")
