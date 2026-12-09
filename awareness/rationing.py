"""Wake rationing: when the needs_now items triage found may wake the awareness session.

A pure decision over the waiting items, so the rules are testable without a model:

- Coalescing window: nothing wakes until the oldest waiting item has waited ``window_minutes`` since
  it was queued; every item that arrived meanwhile rides the same wake, so a burst is one wake. Triage
  itself waits for the same window (``pipeline._triage_due``), so counting from the queue, not from
  triage, keeps a needs_now item's wait at one window.
- Quiet hours: items wait out quiet hours unless their sender is one of the people who matter
  (``awareness.people``, derived from the accounts) or in the ``important_senders`` override.
- The user's word: a sender they said "Don't interrupt me for" never wakes them; their items go to
  the digest (``muted``).
- Daily cap: once ``max_wakes_per_day`` wakes ran in the profile's local day, due items go to the
  digest instead (marked held by the cap, so the digest can say how many).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Sequence

from awareness.people import PeopleView
from awareness.queue import QueuedChange
from awareness.settings import AwarenessSettings

__all__ = ["WakePlan", "daily_limit_line", "plan_wake", "stepped_in_line"]


def stepped_in_line(wakes_today: int) -> str:
    """How often Hermes interrupted today, with no denominator: the cap is a budget guard, not a
    number the user is asked to track."""
    return f"Hermes stepped in {wakes_today} {'time' if wakes_today == 1 else 'times'} today"


def daily_limit_line(held_today: int) -> str:
    """The one line naming the cap, only once it held something back today ("" before that)."""
    return f"Daily limit reached: Hermes saved {held_today} more for your digest" if held_today > 0 else ""


@dataclass(frozen=True)
class WakePlan:
    wake: tuple[QueuedChange, ...] = ()
    held_by_cap: tuple[QueuedChange, ...] = ()
    waiting: int = 0
    muted: tuple[QueuedChange, ...] = ()  # senders the user asked not to be interrupted for


def _queued(item: QueuedChange) -> datetime:
    return datetime.fromisoformat(item.received_at)


def plan_wake(pending: Sequence[QueuedChange], *, now: datetime, settings: AwarenessSettings,
              wakes_today: int, people: PeopleView = PeopleView()) -> WakePlan:
    muted = tuple(item for item in pending if people.is_muted(item.sender_ids))
    pending = [item for item in pending if item not in muted]
    quiet = settings.in_quiet_hours(now)
    due = [item for item in pending if not quiet or settings.is_important(item.sender_ids)
           or people.breaks_quiet(item.sender_ids)]
    if not due:
        return WakePlan(waiting=len(pending), muted=muted)
    # A zero window wakes in the tick that triaged the item, even one queued after the tick's ``now``
    # was read (a watcher running alongside), whose elapsed time is slightly negative.
    if settings.window_minutes > 0 and now - min(_queued(item) for item in due) < timedelta(minutes=settings.window_minutes):
        return WakePlan(waiting=len(pending), muted=muted)
    rest = len(pending) - len(due)
    if wakes_today >= settings.max_wakes_per_day:
        return WakePlan(held_by_cap=tuple(due), waiting=rest, muted=muted)
    return WakePlan(wake=tuple(due), waiting=rest, muted=muted)
