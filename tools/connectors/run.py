"""The one lifecycle every connection operation follows, whatever the target kind.

``run_operation`` serves a tool call: it opens the operation, lets the kind prepare its targets (a managed mint, an
MCP configuration check) and shows the Connect card (``connect_card.py``) until every target is resolved, the person
is done with it, the deadline passes or the turn is stopped. ``drive_account_operation`` serves the Connectors page,
which has no card: the page reads and answers the operation by its id."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from tools.cards.run import CardChannel
from tools.connectors import live
from tools.connectors.connect_card import show_connect_card
from tools.connectors.contract import SettleReason
from tools.connectors.operation import ConnectionOperation, Target

WATCH_INTERVAL_SECONDS = 5.0
# The interrupt flag has no wake hook, so the tick sleep is sliced and the flag read each slice.
_WAKE_SLICE_SECONDS = 0.25


def _cancel_unless_running(_target: Target, running: bool) -> Optional[str]:
    return None if running else ""


@dataclass
class Kind:
    """Per-kind hooks. ``prepare`` runs once before the card; ``observe`` runs every tick and may
    transition targets; ``run`` starts one target the person approved, or runs a failed one again, with the
    values they gave; ``note`` is the model-facing guidance appended to the settled result."""

    prepare: Callable[[ConnectionOperation], None]
    observe: Callable[[ConnectionOperation], None]
    run: Callable[[ConnectionOperation, Target, dict[str, str]], None]
    note: str
    # Calls off a target the person skips, whose run may still be going; returns what it had already done, in words,
    # or None when it cannot be stopped any more.
    cancel: Callable[[Target, bool], Optional[str]] = _cancel_unless_running
    # A display card shows the list of apps, with these pinned, instead of targets.
    suggested: Optional[list[str]] = None
    # Replaces the per-target result for an operation the model reads differently (the display card).
    result: Optional[Callable[[ConnectionOperation], dict[str, Any]]] = None


def run_operation(
    targets: list[Target],
    kind: Kind,
    *,
    session_key: str,
    tool_call_id: Optional[str],
    channel: CardChannel,
    tick_seconds: Optional[float] = None,
    call: Optional[Any] = None,
) -> str:
    """Block the tool thread until the operation settles; return the tool's JSON string."""
    return open_and_drive(
        ConnectionOperation(targets, session_key=session_key, tool_call_id=tool_call_id, call=call),
        kind,
        channel=channel,
        tick_seconds=tick_seconds,
    )


def open_and_drive(operation: ConnectionOperation, kind: Kind, *, channel: CardChannel,
                   tick_seconds: Optional[float] = None) -> str:
    """Register ``operation`` as the session's open one and hold the tool thread until it settles; one open per
    session. The links stay on the card, never in the result."""
    try:
        live.open(operation)
    except live.OperationAlreadyOpen as exc:
        from tools.registry import tool_error

        return tool_error(
            f"a connection operation is already open in this session ({exc.existing.op_id}); it settles "
            "when the user finishes with the card, on Continue, or at its deadline. Do not start another."
        )
    try:
        kind.prepare(operation)
        if not operation.settle_if_all_resolved() and not operation.settled:
            show_connect_card(operation, kind, channel,
                              tick_seconds=WATCH_INTERVAL_SECONDS if tick_seconds is None else tick_seconds)
    finally:
        live.close(operation)
    if kind.result is not None:
        return json.dumps(kind.result(operation), ensure_ascii=False)
    return json.dumps({**operation.result(with_urls=False), "status": "settled", "note": kind.note}, ensure_ascii=False)


def drive_account_operation(operation: ConnectionOperation, kind: Kind, *, on_prepared: Callable[[], None],
                            tick_seconds: float) -> None:
    """Drive an operation the Connectors page opened, on its own thread."""
    try:
        kind.prepare(operation)
        operation.settle_if_all_resolved()
        on_prepared()
        _watch(operation, kind, tick_seconds)
    finally:
        live.close(operation)


def _watch(operation: ConnectionOperation, kind: Kind, tick_seconds: float) -> None:
    from tools.context import is_interrupted

    while not operation.settled:
        if is_interrupted():
            operation.settle(SettleReason.interrupt)
            return
        if time.time() >= operation.deadline_at:
            operation.settle(SettleReason.deadline)
            return
        kind.observe(operation)
        # The card or the clock may have settled the op during the read; its result is frozen.
        if operation.settled or operation.settle_if_all_resolved():
            return
        _sleep_until_wake(operation, tick_seconds)


def _sleep_until_wake(operation: ConnectionOperation, tick: float) -> None:
    """Sleep up to one tick, leaving early on ``wake``, the deadline, or the interrupt flag."""
    from tools.context import is_interrupted

    until = min(time.time() + tick, operation.deadline_at)
    while not operation.settled and not is_interrupted():
        remaining = until - time.time()
        if remaining <= 0:
            break
        if operation.wake.wait(min(_WAKE_SLICE_SECONDS, remaining)):
            break
    operation.wake.clear()
