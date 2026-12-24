"""The one life every card has: shown, answered, updated, settled.

``run_card`` holds the tool thread. It shows the card through a ``CardChannel`` (one per transport), checks each
answer against what the person saw, hands it to the card's handler, and shows the card again at the next
revision while the handler leaves it open. The first settlement is final.
"""

from __future__ import annotations

import logging
import queue
import time
import uuid
from collections.abc import Callable
from typing import Any, Generic, Protocol

from pydantic import ValidationError

from tools.cards.model import (
    SETTLED_STATES,
    CardAnswer,
    CardDefinition,
    CardState,
    D,
    InvalidAnswer,
    check_answer,
)
from tools.context import is_interrupted

logger = logging.getLogger(__name__)

# The interrupt flag has no wake hook, so a wait is cut into slices that read it.
_WAIT_SLICE_SECONDS = 0.25


class CardChannel(Protocol):
    """How cards reach the people attached to one session."""

    def ask(self, request: dict[str, Any], on_answer: Callable[[dict[str, Any] | None], None]) -> Callable[[str], None]:
        """Show *request*; ``on_answer`` gets the answer, or None when none can come any more. Returns
        ``withdraw(reason)``."""
        ...

    def publish(self, update: dict[str, Any]) -> None:
        """Send a ``card.update`` to every client that holds the card."""
        ...


class Card(Generic[D]):
    def __init__(self, definition: CardDefinition[D], data: D, *, timeout_seconds: float,
                 tool_call_id: str | None = None):
        self.id = f"card_{uuid.uuid4().hex[:12]}"
        self.definition = definition
        self.data = data
        self.state = CardState.open
        self.rev = 1
        self.outcome: str | None = None
        self.deadline_at = time.time() + timeout_seconds
        self.tool_call_id = tool_call_id

    @property
    def settled(self) -> bool:
        return self.state in SETTLED_STATES

    def change(self, *, data: D | None = None, state: CardState | None = None, outcome: str | None = None) -> None:
        """Move an unsettled card; a settled one keeps what the person was told."""
        if self.settled:
            return
        self.data = self.data if data is None else data
        self.state = self.state if state is None else state
        self.outcome = outcome or self.outcome
        self.rev += 1

    def wire(self) -> dict[str, Any]:
        view = self.definition.view(self.data)
        return {"card_id": self.id, "rev": self.rev, "state": self.state.value, "deadline_at": self.deadline_at,
                "tool_call_id": self.tool_call_id, "outcome": self.outcome, "view": view.model_dump(mode="json"),
                "card": {"type": self.definition.type, "data": self.data.model_dump(mode="json")}}


def run_card(
    card: Card[D],
    channel: CardChannel,
    *,
    on_answer: Callable[[Card[D], CardAnswer], None],
    observe: Callable[[Card[D]], None] = lambda _card: None,
    tick_seconds: float = 5.0,
) -> Card[D]:
    """Drive *card* until it settles. ``on_answer`` runs for a press of any action but the decline one, and
    ``observe`` once per tick and before the card ends without a yes; either may ``change`` the card."""
    answers: queue.SimpleQueue[dict[str, Any] | None] = queue.SimpleQueue()
    withdraw: Callable[[str], None] | None = None
    shown_rev, next_look = 0, 0.0
    try:
        while not card.settled:
            if is_interrupted():
                card.change(state=CardState.withdrawn)
                break
            if time.time() >= card.deadline_at:
                _end(card, CardState.expired, observe)
                break
            if withdraw is None:
                shown_rev = card.rev
                withdraw = channel.ask(card.wire(), answers.put)
            if (raw := _next_answer(answers)) is not _NOTHING:
                withdraw = None
                _take(card, raw, on_answer, observe, channel)
            if not card.settled and time.monotonic() >= next_look:
                observe(card)
                next_look = time.monotonic() + tick_seconds
            if withdraw is not None and not card.settled and card.rev != shown_rev:
                # What the person sees changed under the open question, so it is asked again as it stands now.
                withdraw("resolved")
                withdraw = None
    except BaseException:
        card.change(state=CardState.withdrawn)
        raise
    finally:
        if withdraw is not None:
            withdraw(_WITHDRAW_REASONS.get(card.state, "resolved"))
        channel.publish(card.wire())
    logger.info("card %s (%s) settled: %s", card.id, card.definition.type, card.state.value)
    return card


_NOTHING: Any = object()
_WITHDRAW_REASONS = {CardState.expired: "timeout", CardState.withdrawn: "interrupted"}


def _next_answer(answers: queue.SimpleQueue[dict[str, Any] | None]) -> Any:
    try:
        return answers.get(timeout=_WAIT_SLICE_SECONDS)
    except queue.Empty:
        return _NOTHING


def _end(card: Card[D], state: CardState, observe: Callable[[Card[D]], None]) -> None:
    """End the card without a yes. The person may have answered elsewhere since the last look, and that stands."""
    observe(card)
    card.change(state=state)


def _take(card: Card[D], raw: dict[str, Any] | None, on_answer: Callable[[Card[D], CardAnswer], None],
          observe: Callable[[Card[D]], None], channel: CardChannel) -> None:
    if raw is None:
        _end(card, CardState.withdrawn, observe)
        return
    view = card.definition.view(card.data)
    try:
        answer = CardAnswer.model_validate(raw)
        check_answer(view, card.rev, answer)
    except (ValidationError, InvalidAnswer) as exc:
        # The values may hold a secret, so only the kind of problem is logged.
        logger.info("card %s: answer refused (%s)", card.id, type(exc).__name__)
        return
    if answer.action is None:
        _end(card, CardState.dismissed, observe)
    elif next(a for a in view.actions if a.id == answer.action).role == "decline":
        _end(card, CardState.declined, observe)
    else:
        card.change(state=CardState.working)
        channel.publish(card.wire())
        on_answer(card, answer)
