"""Connect cards for clients that draw no cards: Hermes Tern, and Hermes Desktop 1.1 and older.

They get the card as a ``connection.request`` event, follow it through ``connection.update`` and answer with calls.
``EventClients`` repeats the card to them and turns a call into a press on it, so the card stays the only place where
an answer is checked and carried out. Every frame names its card: a client that draws cards has it already.

Delete this file, ``gateway/session_connections.py`` and their callers once Tern draws cards and no supported Desktop
predates them.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tools.cards.connect import CONTINUE, RUN, SAID, SAY, SKIP, field_id
from tools.cards.model import CardAnswer, CardView, InvalidAnswer, check_answer
from tools.cards.run import CardChannel
from tools.connectors.contract import LINK_STILL_VALID, NOT_ALLOWED, SETTLED, UNKNOWN_TARGET, TargetState
from tools.connectors.operation import OPERATION_DEADLINE_SECONDS, ConnectionOperation
from tools.connectors.ui_payload import connector_ui_payload

# How long a call waits for its press to show on the card before it answers.
_PRESS_SECONDS = 30.0

# A skip of such a row comes too late, and says nothing about the others.
_ENDED = (TargetState.connected, TargetState.skipped, TargetState.not_connected)

_open: dict[str, EventClients] = {}  # by operation id


def of(operation: ConnectionOperation) -> EventClients | None:
    return _open.get(operation.op_id)


def request_payload(operation: ConnectionOperation | None) -> dict[str, Any] | None:
    """The open card as ``connection.request`` carries it, or None."""
    clients = of(operation) if operation is not None else None
    return clients.request_payload() if clients is not None and clients.shown else None


def card_id(operation: ConnectionOperation) -> str:
    """Known before the card is shown: the rows can move while the operation is still being prepared."""
    return f"card_{operation.op_id}"


class EventClients:
    """``CardChannel`` that also reaches the clients without cards."""

    def __init__(self, channel: CardChannel, operation: ConnectionOperation):
        self._channel = channel
        self._operation = operation
        self._changed = threading.Condition()
        self._request: dict[str, Any] = {}
        self._question: _Question | None = None
        self._presses: deque[_Press] = deque()
        self._sent: _Press | None = None
        self._ended = False

    def __enter__(self) -> EventClients:
        _open[self._operation.op_id] = self
        return self

    def __exit__(self, *_exc: object) -> None:
        _open.pop(self._operation.op_id, None)
        with self._changed:
            self._ended = True
            self._changed.notify_all()

    @property
    def shown(self) -> bool:
        return bool(self._request)

    def request_payload(self) -> dict[str, Any]:
        snapshot = self._operation.snapshot()
        data = self._request["card"]["data"]
        return connector_ui_payload({
            "card_id": card_id(self._operation), "op_id": self._operation.op_id, "seq": snapshot["seq"],
            "deadline_at": self._operation.deadline_at, "timeout_seconds": OPERATION_DEADLINE_SECONDS,
            "targets": snapshot["targets"], "tool_call_id": self._operation.tool_call_id, "display": data.get("display")})

    # -- the card's side ---------------------------------------------------------------------

    def draws(self, card_type: str) -> bool:
        return self._channel.draws(card_type)

    def send(self, event: str, payload: dict[str, Any]) -> None:
        if event == "card.update":
            self._sent = None  # the card moved to working, or ended: it took the answer
        self._channel.send(event, payload)

    def ask(self, request: dict[str, Any], on_answer: Callable[[dict[str, Any] | None], None]) -> Callable[[str], None]:
        first = not self._request
        question = _Question(on_answer)
        with self._changed:
            self._request = request
            if self._sent is not None:
                # A row changed while the press was on its way, so the card did not take it.
                self._presses.appendleft(self._sent)
                self._sent = None
        if first:
            self.send("connection.request", self.request_payload())
        question.withdraw = self._channel.ask(request, question.answer)
        with self._changed:
            self._question = question
            self._changed.notify_all()
        self._press_next()
        return lambda reason: self._withdraw(question, reason)

    def _withdraw(self, question: _Question, reason: str) -> None:
        with self._changed:
            if self._question is question:
                self._question = None
        question.withdraw(reason)

    # -- the calls' side ---------------------------------------------------------------------

    def respond(self, targets: list[tuple[str, dict[str, str] | None]], *, said: str | None, end: bool) -> bool:
        """``targets`` pairs a row with the values to run it with, or None to skip it. Returns whether the card ended;
        raises :class:`InvalidAnswer` for an answer the card does not offer."""
        self._wait(lambda: self._shows([name for name, _env in targets]))
        presses = [(f"{SKIP}:{name}", {}) if env is None else (f"{RUN}:{name}", self._values(name, env))
                   for name, env in targets if env is not None or self._row_state(name) not in _ENDED]
        approved = [name for name, env in targets if env is not None]
        if end and approved:
            # The rest ends only once the approved rows are carried out: their outcome belongs to the result.
            self._press(presses, lambda: not self._working(approved), self._operation.remaining_seconds())
            presses = []
        if said is not None:
            presses.append((SAY, {SAID: said}))
        elif end:
            presses.append((CONTINUE, {}))
        self._press(presses)
        return self._ended or self._operation.settled

    def run_again(self, names: list[str]) -> str | None:
        """Try again on failed rows, once their new attempt shows; the reason when there is none to make."""
        targets = [self._operation.target(name) for name in names]
        if any(target is None for target in targets):
            return UNKNOWN_TARGET
        if any(target.state not in (TargetState.failed, TargetState.expired) for target in targets if target is not None):
            return LINK_STILL_VALID
        if self._operation.settled:
            return SETTLED
        # A failed row can be run again once the run that failed is over.
        self._wait(lambda: self._shows(names) and not self._working(names))
        try:
            self._press([(f"{RUN}:{name}", {}) for name in names], lambda: not self._working(names))
        except InvalidAnswer:
            return NOT_ALLOWED
        return None

    def _values(self, name: str, env: dict[str, str]) -> dict[str, str | bool]:
        kinds = {field["id"]: field["kind"] for field in self._request["view"]["fields"]}
        named = {field_id(key, name): value for key, value in env.items()}
        return {field: value == "1" if kinds[field] == "toggle" else value
                for field, value in named.items() if field in kinds}

    def _shows(self, names: list[str]) -> bool:
        """The card is redrawn a moment after a row moves, and those clients hear of the move first."""
        drawn = {target["name"]: target["state"] for target in self._request["card"]["data"]["targets"]}
        return all(drawn.get(name) == self._row_state(name) for name in names)

    def _working(self, names: list[str]) -> set[str]:
        return set(names) & set(self._request["card"]["data"].get("working", ()))

    def _row_state(self, name: str) -> TargetState | None:
        target = self._operation.target(name)
        return target.state if target is not None else None

    def _wait(self, until: Callable[[], bool], timeout: float = _PRESS_SECONDS) -> None:
        with self._changed:
            self._changed.wait_for(lambda: self._ended or until(), timeout=timeout)

    def _press(self, answers: list[tuple[str, dict[str, str | bool]]], shown: Callable[[], bool] = lambda: True,
               timeout: float = _PRESS_SECONDS) -> None:
        """Queue the presses and wait until the card has taken them and *shown* what they did."""
        view = CardView.model_validate(self._request["view"])
        for action, values in answers:
            check_answer(view, 0, CardAnswer(rev=0, action=action, values=values))
        presses = [_Press(action, values, self._row_state(action.partition(":")[2])) for action, values in answers]
        with self._changed:
            self._presses.extend(presses)
        self._press_next()
        self._wait(lambda: self._question is not None and not any(press in self._presses for press in presses) and shown(),
                   timeout)

    def _press_next(self) -> None:
        with self._changed:
            while self._presses and not self._stands(self._presses[0]):
                self._presses.popleft()
                self._changed.notify_all()
            question = self._question
            # A question another client answered first leaves the press waiting for the next one.
            if question is None or not self._presses or not question.claim():
                return
            self._question = None
            press = self._sent = self._presses.popleft()
            answer = {"rev": self._request["rev"], "action": press.action, "values": press.values}
        question.withdraw("resolved")  # the clients that drew it stop showing it
        question.on_answer(answer)

    def _stands(self, press: _Press) -> bool:
        """Not an approval of a row that moved on: another client gave one, and it must not become a second run."""
        verb, _, name = press.action.partition(":")
        if verb == RUN and press.row_state != self._row_state(name):
            return False
        try:
            check_answer(CardView.model_validate(self._request["view"]), 0, CardAnswer(rev=0, action=press.action, values=press.values))
        except InvalidAnswer:
            return False
        return True


@dataclass(eq=False)
class _Press:
    action: str
    values: dict[str, str | bool]
    row_state: TargetState | None  # of the row it names, when the person pressed


class _Question:
    """One question takes one answer, whoever gives it first."""

    def __init__(self, on_answer: Callable[[dict[str, Any] | None], None]):
        self.on_answer = on_answer
        self.withdraw: Callable[[str], None] = lambda _reason: None
        self._free = threading.Lock()

    def claim(self) -> bool:
        return self._free.acquire(blocking=False)

    def answer(self, raw: dict[str, Any] | None) -> None:
        if self.claim():
            self.on_answer(raw)
