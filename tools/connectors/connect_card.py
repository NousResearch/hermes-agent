"""Shows one connection operation as a Connect card and carries out what the person presses.

The operation owns every row's state; the card is drawn from it again whenever it changes. A press that starts work
runs on its own thread, so a slow install holds up neither the other rows nor Stop.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from agent.memory_provider import spawn_context_thread
from tools.cards.connect import CONNECT, RUN, SAID, SAY, SKIP, SKIP_REST, ConnectData
from tools.cards.model import CardAnswer, CardState
from tools.cards.run import Card, CardChannel, run_card
from tools.connectors.contract import Actor, SettleReason, TargetState
from tools.connectors.event_clients import EventClients, card_id
from tools.connectors.operation import ConnectionOperation, IllegalTransition, Target
from tools.connectors.ui_payload import connector_ui_payload

if TYPE_CHECKING:
    from tools.connectors.run import Kind

logger = logging.getLogger(__name__)

# Sending a message instead of answering ends the card as Continue does.
_SETTLED_BY = {CardState.expired: SettleReason.deadline, CardState.withdrawn: SettleReason.interrupt}


def show_connect_card(operation: ConnectionOperation, kind: Kind, channel: CardChannel, *, tick_seconds: float) -> None:
    """Hold the tool thread until *operation* settles."""
    rows = _Rows(operation, kind, tick_seconds)
    card = Card(CONNECT, rows.data(), timeout_seconds=operation.remaining_seconds(),
                tool_call_id=operation.tool_call_id, card_id=card_id(operation))
    with EventClients(channel, operation) as clients:
        run_card(card, clients, on_answer=rows.answer, observe=rows.look, tick_seconds=0)
        operation.settle(_SETTLED_BY.get(card.state, SettleReason.continue_))


class _Rows:
    def __init__(self, operation: ConnectionOperation, kind: Kind, tick_seconds: float):
        self._operation = operation
        self._kind = kind
        self._tick_seconds = tick_seconds
        self._next_look = 0.0
        self._runs: dict[str, threading.Thread] = {}
        self._last_key: tuple[int, tuple[str, ...]] | None = None

    def _working(self) -> tuple[str, ...]:
        return tuple(target.name for target in self._operation.targets if self._running(target.name))

    def data(self, snapshot: dict | None = None, working: tuple[str, ...] | None = None) -> ConnectData:
        snapshot = self._operation.snapshot() if snapshot is None else snapshot
        working = self._working() if working is None else working
        self._last_key = (snapshot["seq"], working)
        return ConnectData.model_validate({
            "op_id": self._operation.op_id,
            "targets": connector_ui_payload(snapshot["targets"]),
            "working": list(working),
            "display": None if self._kind.suggested is None else {"suggested": self._kind.suggested},
        })

    def look(self, card: Card[ConnectData]) -> None:
        operation = self._operation
        if operation.wake.is_set() or time.monotonic() >= self._next_look:
            operation.wake.clear()
            self._kind.observe(operation)
            self._next_look = time.monotonic() + self._tick_seconds
        self._redraw(card)

    def answer(self, card: Card[ConnectData], answer: CardAnswer) -> None:
        verb, _, name = str(answer.action).partition(":")
        _PRESSES[verb](self, name, answer.values)
        self._redraw(card, force_open=True)

    def _redraw(self, card: Card[ConnectData], *, force_open: bool = False) -> None:
        settled = self._operation.settle_if_all_resolved() or self._operation.settled
        snapshot = self._operation.snapshot()
        working = self._working()
        key = (snapshot["seq"], working)
        if not settled and not force_open and key == self._last_key:
            return
        data = self.data(snapshot, working)
        if settled:
            card.change(data=data, state=CardState.done)
        elif force_open or data != card.data:
            card.change(data=data, state=CardState.open if force_open else None)

    def _run(self, name: str, values: dict[str, str | bool]) -> None:
        target = self._operation.target(name)
        if target is None:
            return
        env = {key.partition(":")[0]: _text(value) for key, value in values.items()}
        self._runs[name] = spawn_context_thread(self._carry_out, name=f"connect-{name}", args=(target, env))
        self._runs[name].start()

    def _carry_out(self, target: Target, env: dict[str, str]) -> None:
        try:
            self._kind.run(self._operation, target, env)
        except IllegalTransition:
            logger.debug("connection op %s: %s moved on before its run did", self._operation.op_id, target.name)
        except Exception:
            logger.exception("connection op %s: running %s failed", self._operation.op_id, target.name)

    def _running(self, name: str) -> bool:
        return name in self._runs and self._runs[name].is_alive()

    def _skip(self, name: str, _values: dict[str, str | bool]) -> None:
        target = self._operation.target(name)
        if target is not None:
            self._call_off(target)

    def _call_off(self, target: Target) -> bool:
        """False for a run that cannot be stopped: its row goes on to say how it ended."""
        kept = self._kind.cancel(target, self._running(target.name))
        if kept is None:
            return False
        try:
            self._operation.transition(target.name, TargetState.skipped, Actor.user, detail=kept or None)
        except IllegalTransition:
            logger.debug("connection op %s: %s ended before it was skipped", self._operation.op_id, target.name)
        return True

    def _skip_rest(self, _name: str, _values: dict[str, str | bool]) -> None:
        waiting = [target for target in self._operation.targets if _waits_on_the_person(target)]
        if not any([self._call_off(target) for target in waiting]):
            self._operation.settle(SettleReason.continue_)

    def _say(self, _name: str, values: dict[str, str | bool]) -> None:
        self._operation.said = str(values[SAID]).strip() or None
        self._operation.settle(SettleReason.continue_)


_PRESSES: dict[str, Callable[[_Rows, str, dict[str, str | bool]], None]] = {
    RUN: _Rows._run, SKIP: _Rows._skip, SKIP_REST: _Rows._skip_rest, SAY: _Rows._say}


def _text(value: str | bool) -> str:
    return value if isinstance(value, str) else str(int(value))


def _waits_on_the_person(target: Target) -> bool:
    """Not now leaves an install that is already running alone."""
    if target.kind in ("plugin", "skill"):
        return target.state == TargetState.pending
    if target.state == TargetState.initiated:
        return target.kind == "connector" or bool(target.connect_url)
    return not target.resolved
