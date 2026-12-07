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
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

from awareness.watchers import path_get

__all__ = ["FILTERS", "GMAIL_DROP_LABELS", "TickContext"]

GMAIL_DROP_LABELS = frozenset({"SPAM", "TRASH", "SENT", "DRAFT", "CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL"})


@dataclass(frozen=True)
class TickContext:
    now: datetime
    window_days: int
    cursor: Optional[str]


def _gmail(item: Mapping[str, Any], ctx: TickContext) -> Optional[str]:
    labels = item.get("labelIds")
    if isinstance(labels, list) and GMAIL_DROP_LABELS.intersection(str(label) for label in labels):
        return None
    return "email"


def _calendar(item: Mapping[str, Any], ctx: TickContext) -> Optional[str]:
    if path_get(item, ("organizer", "self")) is True or path_get(item, ("creator", "self")) is True:
        return None
    tz = ctx.now.tzinfo
    start = _parse_time(path_get(item, ("start", "dateTime")) or path_get(item, ("start", "date")), tz)
    end = _parse_time(path_get(item, ("end", "dateTime")) or path_get(item, ("end", "date")), tz) or start
    if start is None:
        return None
    if start > ctx.now + timedelta(days=ctx.window_days) or (end is not None and end < ctx.now):
        return None
    return "event_cancelled" if item.get("status") == "cancelled" else "event"


def _parse_time(value: Any, tz: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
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
