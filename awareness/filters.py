"""The free filter in front of the queue: per app, which changed items are worth queueing.

A rule gets the item (after any detail fetch) and the tick's context and returns the change kind to
queue, or None to drop it. Rules drop what is never news to the user, including the user's own
writes, which is also every write Hermes makes on their behalf (it acts as their account): Gmail's
SENT/DRAFT, Calendar events the user organizes, and Slack's ``to:me`` view never lists the user's
own messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

from awareness.watchers import path_get

__all__ = ["CATCH_UP", "FILTERS", "GMAIL_BULK_TABS", "GMAIL_DROP_LABELS", "TickContext", "automated_mail",
           "calendar_at_commit", "calendar_cancelled_slot", "calendar_moved_out", "caught_up"]

GMAIL_DROP_LABELS = frozenset({"SPAM", "TRASH", "SENT", "DRAFT"})
# Gmail's bulk tabs: dropped unless the mail is a reply in a thread. CATEGORY_UPDATES is not among
# them, nor is a no-reply sender: sign-in codes, fraud checks and gate changes arrive that way, so
# they go to triage (batched: one more item in a call that runs anyway, never a call of its own).
GMAIL_BULK_TABS = frozenset({"CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL", "CATEGORY_FORUMS"})
# The first tick of a new watch reads what is already there: only this much of it is new to the user.
CATCH_UP = timedelta(hours=2)


@dataclass(frozen=True)
class TickContext:
    now: datetime
    window_days: int
    cursor: Optional[str]
    # The window's end exactly as the listing asked for it (a whole second, frozen with a resumed query),
    # so what the request bounded and what the filter judges never differ; None: ``now + window_days``.
    horizon: Optional[datetime] = None

    def window_end(self) -> datetime:
        return self.horizon if self.horizon is not None else self.now + timedelta(days=self.window_days)


def _headers(item: Mapping[str, Any]) -> dict[str, str]:
    raw = path_get(item, ("payload", "headers"))
    return {str(h.get("name", "")).lower(): str(h.get("value", "")) for h in raw
            if isinstance(h, Mapping)} if isinstance(raw, list) else {}


def automated_mail(item: Mapping[str, Any]) -> bool:
    """Bulk mail, dropped in code before any model sees it: a mailing-list or bulk header
    (``List-Unsubscribe``, ``Precedence: bulk|list|junk``) or one of Gmail's bulk tabs. A reply in a
    thread (``In-Reply-To``/``References``) is never dropped for its tab."""
    headers = _headers(item)
    if "list-unsubscribe" in headers or headers.get("precedence", "").strip().lower() in {"bulk", "list", "junk"}:
        return True
    labels = item.get("labelIds")
    tabbed = isinstance(labels, list) and bool(GMAIL_BULK_TABS.intersection(str(label) for label in labels))
    return tabbed and not ("in-reply-to" in headers or "references" in headers)


def caught_up(item: Mapping[str, Any], paths: tuple[Any, ...], since: datetime) -> bool:
    """Whether ``item`` happened at or after ``since`` (its time at the first of ``paths`` present:
    epoch milliseconds, epoch seconds or ISO 8601). An item with no readable time is old."""
    for path in paths:
        value = path_get(item, path)
        if value in (None, ""):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            when = _parse_time(value, since.tzinfo)
        else:
            when = datetime.fromtimestamp(number / (1000 if number > 1e11 else 1), since.tzinfo)
        return when is not None and when >= since
    return False


def _gmail(item: Mapping[str, Any], ctx: TickContext) -> Optional[str]:
    labels = item.get("labelIds")
    if isinstance(labels, list) and GMAIL_DROP_LABELS.intersection(str(label) for label in labels):
        return None
    return None if automated_mail(item) else "email"


def _own(item: Mapping[str, Any]) -> bool:
    return path_get(item, ("organizer", "self")) is True or path_get(item, ("creator", "self")) is True


def _calendar_times(item: Mapping[str, Any], ctx: TickContext) -> Optional[tuple[datetime, datetime]]:
    """``(start, end)`` of an event someone else organizes, or None (the user's own, or no start)."""
    if _own(item):
        return None
    tz = ctx.now.tzinfo
    start = _parse_time(path_get(item, ("start", "dateTime")) or path_get(item, ("start", "date")), tz)
    end = _parse_time(path_get(item, ("end", "dateTime")) or path_get(item, ("end", "date")), tz) or start
    return None if start is None else (start, end or start)


def _calendar(item: Mapping[str, Any], ctx: TickContext) -> Optional[str]:
    times = _calendar_times(item, ctx)
    if times is None:
        return None
    start, end = times
    if start >= ctx.window_end() or end < ctx.now:
        return None
    return "event_cancelled" if item.get("status") == "cancelled" else "event"


def calendar_moved_out(item: Mapping[str, Any], ctx: TickContext) -> Optional[str]:
    """The window's end (ISO) when ``_calendar`` dropped ``item`` only because its NEW start is past the
    window (someone else's live event), else None. Such an event is queued only if, where Hermes last saw
    it, it started inside the window: today's meeting postponed three weeks is news; a distant event
    first seen, or moved between two distant starts, is not. That earlier start is known only where the
    rows commit (``queue.commit_tick``), for the pull and the push alike."""
    times = _calendar_times(item, ctx)
    if times is None or item.get("status") == "cancelled":
        return None
    horizon = ctx.window_end()
    return horizon.isoformat() if times[0] >= horizon else None


def calendar_cancelled_slot(item: Mapping[str, Any], ctx: TickContext) -> Optional[str]:
    """The window's end (ISO) for a cancellation listed without its start (an occurrence cancelled on
    its own may carry only ``id``, ``updated``, ``recurringEventId`` and ``originalStartTime``), not the
    user's own as far as it says, else None. Where it was is known only where the rows commit
    (``queue.commit_tick``): its last seen start, else its ``originalStartTime``; it is queued only when
    that was upcoming inside the window, for the pull and the push alike."""
    if item.get("status") != "cancelled" or _own(item):
        return None
    if path_get(item, ("start", "dateTime")) or path_get(item, ("start", "date")):
        return None  # a cancellation with its start is judged by ``_calendar``
    return ctx.window_end().isoformat()


def calendar_at_commit(item: Mapping[str, Any], ctx: TickContext) -> Optional[tuple[str, str, str]]:
    """For a calendar item ``_calendar`` dropped whose row only the commit can judge: ``(kind,
    moved_out_of, cancelled_within)`` (``calendar_moved_out``, ``calendar_cancelled_slot``), else None."""
    if out := calendar_moved_out(item, ctx):
        return "event", out, ""
    if within := calendar_cancelled_slot(item, ctx):
        return "event_cancelled", "", within
    return None


def _parse_time(value: Any, tz: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)  # an RFC 2822 Date header
        except (TypeError, ValueError):
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=tz)


def _slack(item: Mapping[str, Any], ctx: TickContext) -> Optional[str]:
    ts = str(item.get("ts") or "")
    if ctx.cursor and _ts(ts) <= _ts(ctx.cursor):
        return None
    if path_get(item, ("channel", "is_im")) or path_get(item, ("channel", "is_mpim")):
        return "dm"
    return "mention" if "<@" in str(item.get("text") or "") else None


def _ts(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return 0.0


FILTERS: Mapping[str, Callable[[Mapping[str, Any], TickContext], Optional[str]]] = MappingProxyType({
    "gmail": _gmail,
    "googlecalendar": _calendar,
    "slack": _slack,
})
