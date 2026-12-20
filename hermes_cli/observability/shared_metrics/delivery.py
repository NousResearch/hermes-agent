"""Local delivery health for shared metrics: did this install's counts reach the service?

``hermes.telemetry.delivery`` counts the outbox and store's own outcomes, one row per event:
``sent`` (202), ``rejected`` (permanent 400/413 or an unusable row), ``deferred`` (a transient
failure parked the package for a later pass), ``retried`` (an in-pass retry after a transient
failure), ``expired`` (a consented package abandoned unsent: its claim budget ran out on crashes or
local retention removed it), ``overflow`` (deferred store writes a wedged database forced out of
the bounded in-memory queue; the value is the number of lost operations).

Health rows are not activity. They never open a package on their own (a day with only delivery rows
is held and pruned with local history), so a send never schedules another send: no feedback loop and
no install that looks active only because it reported its own delivery.

Imported by the contract at import time: stdlib only at module level.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

DELIVERY_METRIC = "hermes.telemetry.delivery"
DELIVERY_EVENTS = frozenset({"deferred", "sent", "rejected", "expired", "overflow", "retried"})
DELIVERY_DIMENSIONS = {"event": DELIVERY_EVENTS}


def delivery_dimensions(event: str) -> dict[str, str]:
    if event not in DELIVERY_EVENTS:
        raise ValueError(f"Unsupported delivery event: {event}")
    return {"event": event}


def bound_deferred_writes(
    pending: list[Callable[[Any], None]], limit: int
) -> tuple[list[Callable[[Any], None]], int]:
    """Fit a deferred-write queue under ``limit`` without silent loss where avoidable.

    Plain counter increments (objects with ``coalesce_key`` and ``amount``) are additive and commute
    with every other deferred write, so over the limit they fold into their first occurrence. Stateful
    writes (rollup closures, latches) keep their order and are never merged. Only when the folded queue
    still exceeds ``limit`` are the OLDEST entries dropped; the return value counts the operations
    lost (a folded counter entry counts each increment it carried).
    """
    if len(pending) <= limit:
        return pending, 0
    folded: list[Callable[[Any], None]] = []
    first: dict[Any, CounterWrite] = {}
    for item in pending:
        if not isinstance(item, CounterWrite) or item.coalesce_key is None:
            folded.append(item)
            continue
        key = item.coalesce_key
        if key in first:
            first[key].amount += item.amount
            first[key].operations += item.operations
        else:
            first[key] = item
            folded.append(item)
    if len(folded) <= limit:
        return folded, 0
    dropped = folded[: len(folded) - limit]
    lost = sum(getattr(item, "operations", 1) for item in dropped)
    return folded[len(folded) - limit:], lost


class CounterWrite:
    """A deferred, additive counter increment the overflow bound may fold by key."""

    __slots__ = ("_apply", "amount", "coalesce_key", "operations")

    def __init__(self, apply: Callable[[Any, int], None], coalesce_key: Any, amount: int) -> None:
        self._apply = apply
        self.coalesce_key = coalesce_key
        self.amount = amount
        self.operations = 1

    def __call__(self, connection: Any) -> None:
        self._apply(connection, self.amount)
