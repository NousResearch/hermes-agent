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
# A channel tells its other clients that a question is answered before it hands the answer over.
_LATE_ANSWER_SECONDS = 5.0


class CardChannel(Protocol):
    def draws(self, card_type: str) -> bool:
        ...

    def ask(self, request: dict[str, Any], on_answer: Callable[[dict[str, Any] | None], None]) -> Callable[[str], Any]:
        ...

    def send(self, event: str, payload: dict[str, Any]) -> None:
        ...


def channel_for(card_type: str, card_channel: Callable[[], CardChannel | None] | None) -> CardChannel | None:
    channel = card_channel() if card_channel is not None else None
    return channel if channel is not None and channel.draws(card_type) else None


class Card(Generic[D]):
    def __init__(self, definition: CardDefinition[D], data: D, *, timeout_seconds: float,
                 tool_call_id: str | None = None, card_id: str | None = None):
        self.id = card_id or f"card_{uuid.uuid4().hex[:12]}"
        self.definition = definition
        self.data = data
        self.state = CardState.open
        self.rev = 1
        self.outcome: str | None = None
        self.deadline_at = time.time() + timeout_seconds
        self.tool_call_id = tool_call_id
        self._cached_view: tuple[int, Any] | None = None
        self.lost = False

    def give_up(self) -> None:
        self.lost = True

    @property
    def settled(self) -> bool:
        return self.state in SETTLED_STATES

    def change(self, *, data: D | None = None, state: CardState | None = None, outcome: str | None = None) -> None:
        if self.settled:
            return
        self.data = self.data if data is None else data
        self.state = self.state if state is None else state
        self.outcome = outcome or self.outcome
        self.rev += 1

    def view(self):
        if self._cached_view is None or self._cached_view[0] != self.rev:
            self._cached_view = (self.rev, self.definition.view(self.data))
        return self._cached_view[1]

    def wire(self) -> dict[str, Any]:
        return {"card_id": self.id, "rev": self.rev, "state": self.state.value, "deadline_at": self.deadline_at,
                "tool_call_id": self.tool_call_id, "outcome": self.outcome, "view": self.view().model_dump(mode="json"),
                "card": {"type": self.definition.type, "data": self.data.model_dump(mode="json", exclude_none=True)}}


def run_card(
    card: Card[D],
    channel: CardChannel,
    *,
    on_answer: Callable[[Card[D], CardAnswer], None],
    observe: Callable[[Card[D]], None] = lambda _card: None,
    on_decline: Callable[[Card[D]], None] | None = None,
    tick_seconds: float = 5.0,
) -> Card[D]:
    on_decline = on_decline or observe
    answers: queue.SimpleQueue[dict[str, Any] | None] = queue.SimpleQueue()
    withdraw: Callable[[str], Any] | None = None
    shown_rev, next_look = 0, 0.0
    try:
        while not card.settled:
            stopped = is_interrupted()
            if stopped or card.lost or time.time() >= card.deadline_at:
                if not (stopped or card.lost):
                    observe(card)
                ending = CardState.withdrawn if stopped or card.lost else CardState.expired
                if withdraw is not None and not card.settled:
                    # Closed before the last look at the answers, so one taken in time is among them or on its way.
                    on_its_way = withdraw(_WITHDRAW_REASONS[ending]) is False
                    withdraw = None
                    _take_a_last_no(card, answers, on_decline, on_its_way)
                card.change(state=ending)
                break
            if withdraw is None:
                shown_rev = card.rev
                withdraw = channel.ask(card.wire(), answers.put)
            if (raw := _next_answer(answers)) is not _NOTHING:
                # Closes the question still on screen when the answer was to one before it.
                if withdraw is not None:
                    withdraw("resolved")
                withdraw = None
                _take(card, raw, on_answer, on_decline, observe, channel)
            if not card.settled and time.monotonic() >= next_look:
                observe(card)
                next_look = time.monotonic() + tick_seconds
            if withdraw is not None and not card.settled and card.rev != shown_rev:
                withdraw("resolved")
                withdraw = None
    except BaseException:
        card.change(state=CardState.withdrawn)
        raise
    finally:
        if withdraw is not None:
            withdraw(_WITHDRAW_REASONS.get(card.state, "resolved"))
        channel.send("card.update", card.wire())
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
    observe(card)
    card.change(state=state)


def _take_a_last_no(card: Card[D], answers: queue.SimpleQueue[dict[str, Any] | None],
                    on_decline: Callable[[Card[D]], None], on_its_way: bool) -> None:
    while not card.settled:
        try:
            raw = answers.get(timeout=_LATE_ANSWER_SECONDS if on_its_way else 0)
        except queue.Empty:
            return
        on_its_way = False
        if raw is not None and (answer := _checked(card, raw)) is not None and _declines(card, answer):
            _end(card, CardState.declined, on_decline)


def _checked(card: Card[D], raw: dict[str, Any]) -> CardAnswer | None:
    try:
        answer = CardAnswer.model_validate(raw)
        check_answer(card.view(), card.rev, answer)
    except (ValidationError, InvalidAnswer) as exc:
        # The values may hold a secret, so only the kind of problem is logged.
        logger.info("card %s: answer refused (%s)", card.id, type(exc).__name__)
        return None
    return answer


def _declines(card: Card[D], answer: CardAnswer) -> bool:
    return any(a.id == answer.action and a.role == "decline" for a in card.definition.view(card.data).actions)


def _take(card: Card[D], raw: dict[str, Any] | None, on_answer: Callable[[Card[D], CardAnswer], None],
          on_decline: Callable[[Card[D]], None], observe: Callable[[Card[D]], None], channel: CardChannel) -> None:
    if raw is None:
        _end(card, CardState.withdrawn, observe)
        return
    if (answer := _checked(card, raw)) is None:
        return
    if answer.action is None:
        _end(card, CardState.dismissed, observe)
    elif _declines(card, answer):
        _end(card, CardState.declined, on_decline)
    else:
        card.change(state=CardState.working)
        channel.send("card.update", card.wire())
        on_answer(card, answer)
