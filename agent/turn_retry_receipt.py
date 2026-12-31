"""Per-turn retry receipts: one record per recovery episode, kept until its final outcome.

The tool-shape counters (``_invalid_json_retries`` / ``_invalid_tool_retries``) reset between
recovery rounds, and provider backoff waits leave no trace on the result. A receipt survives
both: it opens on the first retry of a cause, counts every attempt, and closes exactly once as

- ``repaired``: a later response or request went through,
- ``exhausted``: the recovery budget ran out and the turn ended failed,
- ``stopped``: the user (or an interrupt) ended the wait or turn first.

Receipts carry counts only (characters discarded versus already shown, seconds waited), never
the text itself, so exporting them cannot replay a reply the user already saw. Resolved
receipts land on the turn result as ``retry_receipts`` and as one status line each.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable, Iterator, Optional, TypeVar

_R = TypeVar("_R")

REPAIRED, EXHAUSTED, STOPPED = "repaired", "exhausted", "stopped"
_CAUSE_LABELS = {
    "invalid_tool_args": "invalid tool arguments",
    "invalid_tool_name": "unknown tool name",
    "provider_delay": "provider retry wait",
}
_lock = threading.Lock()


class _TurnReceipts:
    __slots__ = ("agent", "open", "resolved")

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.open: dict[str, dict[str, Any]] = {}
        self.resolved: list[dict[str, Any]] = []


# The running turn's receipts, bound by ``turn_scope`` (``turn_scoped`` on ``run_conversation``). Code
# reached outside a turn, or for another agent than the one whose turn runs (a stub, a child agent
# called in-thread), finds no receipts and books nothing. A context variable rather than a table
# keyed on the agent: any agent object works (no weakref or hash needed) and nothing outlives the turn.
_CURRENT: ContextVar[Optional[_TurnReceipts]] = ContextVar("turn_retry_receipts", default=None)


@contextmanager
def turn_scope(agent: Any) -> Iterator[None]:
    """Open a fresh receipt list for ``agent``'s turn; the enclosing turn's list is restored after."""
    token = _CURRENT.set(_TurnReceipts(agent))
    try:
        yield
    finally:
        _CURRENT.reset(token)


def turn_scoped(run: Callable[..., _R]) -> Callable[..., _R]:
    """Run ``run(agent, ...)`` inside ``turn_scope(agent)``, so its ``export`` reads this turn's receipts."""
    @wraps(run)
    def scoped(agent: Any, *args: Any, **kwargs: Any) -> _R:
        with turn_scope(agent):
            return run(agent, *args, **kwargs)
    return scoped


def _turn(agent: Any) -> Optional[_TurnReceipts]:
    turn = _CURRENT.get()
    return turn if turn is not None and turn.agent is agent else None


def _visible_len(agent: Any, text: Any) -> int:
    if not isinstance(text, str) or not text:
        return 0
    return len(agent._strip_think_blocks(text).strip())


def note_attempt(agent: Any, cause: str, *, response_text: Any = None, discarded: bool = False,
                 waited_s: float = 0.0) -> None:
    """Book one retry of ``cause``. ``response_text`` of a response the loop throws away
    (``discarded``) splits into what was already streamed to the user and what never showed."""
    with _lock:
        turn = _turn(agent)
        if turn is None:
            return
        receipt = turn.open.setdefault(cause, {
            "cause": cause, "attempts": 0, "discarded_chars": 0, "delivered_chars": 0, "waited_s": 0.0,
        })
        receipt["attempts"] += 1
        receipt["waited_s"] = round(receipt["waited_s"] + max(0.0, waited_s), 1)
        if discarded:
            total = _visible_len(agent, response_text)
            delivered = min(total, _visible_len(agent, agent._current_streamed_assistant_text))
            receipt["delivered_chars"] += delivered
            receipt["discarded_chars"] += total - delivered


def resolve(agent: Any, cause: str, resolution: str) -> Optional[dict[str, Any]]:
    """Close the open receipt for ``cause`` (no-op when none is open) and announce it."""
    with _lock:
        turn = _turn(agent)
        if turn is None:
            return None
        receipt = turn.open.pop(cause, None)
        if receipt is None:
            return None
        receipt["resolution"] = resolution
        turn.resolved.append(receipt)
    agent._emit_diagnostic_status(describe(receipt))
    return receipt


def describe(receipt: dict[str, Any]) -> str:
    n = receipt["attempts"]
    parts = [f"{n} attempt{'s' if n != 1 else ''}"]
    if receipt["waited_s"]:
        parts.append(f"waited {receipt['waited_s']:.1f}s")
    if receipt["discarded_chars"] or receipt["delivered_chars"]:
        parts.append(f"{receipt['discarded_chars']} chars discarded, {receipt['delivered_chars']} already shown")
    label = _CAUSE_LABELS.get(receipt["cause"], receipt["cause"])
    return f"↻ Retry {receipt['resolution']}: {label} ({', '.join(parts)})"


def export(agent: Any, result: Any) -> None:
    """Close every still-open receipt from the turn's outcome and attach the list."""
    if not isinstance(result, dict):
        return
    outcome = (STOPPED if result.get("interrupted") else
               REPAIRED if result.get("completed") and not result.get("failed") else EXHAUSTED)
    with _lock:
        turn = _turn(agent)
        if turn is None:
            return
        open_causes = list(turn.open)
    for cause in open_causes:
        resolve(agent, cause, outcome)
    with _lock:
        receipts = [dict(r) for r in turn.resolved]
    if receipts:
        result["retry_receipts"] = receipts
