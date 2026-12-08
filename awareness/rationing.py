"""Wake rationing: when the needs_now items triage found may wake the awareness session.

A pure decision over the waiting items, so the rules are testable without a model:

- Coalescing window: nothing wakes until the oldest waiting item has waited ``window_minutes``; every
  item that arrived meanwhile rides the same wake, so a burst is one wake.
- Quiet hours: items wait out quiet hours unless their sender is in ``important_senders``.
- Daily cap: once ``max_wakes_per_day`` wakes ran in the profile's local day, due items go to the
  digest instead (marked held by the cap, so the digest can say how many).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Sequence

from awareness.queue import QueuedChange
from awareness.settings import AwarenessSettings

__all__ = ["WakePlan", "plan_wake"]


@dataclass(frozen=True)
class WakePlan:
    wake: tuple[QueuedChange, ...] = ()
    held_by_cap: tuple[QueuedChange, ...] = ()
    waiting: int = 0


def _triaged(item: QueuedChange) -> datetime:
    return datetime.fromisoformat(item.triaged_at or item.received_at)


def plan_wake(pending: Sequence[QueuedChange], *, now: datetime, settings: AwarenessSettings,
              wakes_today: int) -> WakePlan:
    quiet = settings.in_quiet_hours(now)
    due = [item for item in pending if not quiet or settings.is_important(item.sender_ids)]
    if not due:
        return WakePlan(waiting=len(pending))
    # A zero window wakes in the tick that triaged the item: that tick's ``now`` was taken before the
    # triage stamped ``triaged_at``, so the elapsed time is slightly negative, never "the window passed".
    if settings.window_minutes > 0 and now - min(_triaged(item) for item in due) < timedelta(minutes=settings.window_minutes):
        return WakePlan(waiting=len(pending))
    rest = len(pending) - len(due)
    if wakes_today >= settings.max_wakes_per_day:
        return WakePlan(held_by_cap=tuple(due), waiting=rest)
    return WakePlan(wake=tuple(due), waiting=rest)
