"""The free filter in front of the queue: per app, which changed items are worth queueing.

A rule gets the item (after any detail fetch) and the tick's context and returns the change kind to
queue, or None to drop it. Rules drop what is never news to the user, including the user's own
writes, which is also every write Hermes makes on their behalf (it acts as their account): Gmail's
SENT/DRAFT, Calendar events the user organizes, and Slack's ``to:me`` view never lists the user's
own messages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parseaddr, parsedate_to_datetime
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

from awareness.watchers import path_get

__all__ = ["CATCH_UP", "FILTERS", "GMAIL_DROP_LABELS", "TickContext", "automated_mail", "caught_up"]

GMAIL_DROP_LABELS = frozenset({"SPAM", "TRASH", "SENT", "DRAFT"})
# Gmail's own sorting into tabs other than Primary: dropped unless the mail is a reply in a thread.
GMAIL_CATEGORY_TABS = frozenset({"CATEGORY_PROMOTIONS", "CATEGORY_UPDATES", "CATEGORY_SOCIAL", "CATEGORY_FORUMS"})
# The first tick of a new watch reads what is already there: only this much of it is new to the user.
CATCH_UP = timedelta(hours=2)
_NOREPLY = re.compile(r"(^|[._+-])(no-?reply|do-?not-?reply|donotreply|mailer-daemon|notifications?)([._+-]|@)",
                      re.IGNORECASE)


@dataclass(frozen=True)
class TickContext:
    now: datetime
    window_days: int
    cursor: Optional[str]


def _headers(item: Mapping[str, Any]) -> dict[str, str]:
    raw = path_get(item, ("payload", "headers"))
    return {str(h.get("name", "")).lower(): str(h.get("value", "")) for h in raw
            if isinstance(h, Mapping)} if isinstance(raw, list) else {}


def automated_mail(item: Mapping[str, Any]) -> bool:
    """Clearly machine-sent mail, dropped in code before any model sees it: a mailing-list or bulk
    header, a no-reply sender, or one of Gmail's non-Primary tabs. A reply in a thread
    (``In-Reply-To``/``References``) from a person is never dropped, even from a category tab."""
    headers = _headers(item)
    sender = parseaddr(headers.get("from") or str(item.get("from") or item.get("sender") or ""))[1]
    if "list-unsubscribe" in headers or headers.get("precedence", "").strip().lower() in {"bulk", "list", "junk"}:
        return True
    if sender and _NOREPLY.search(sender.split("@", 1)[0] + "@"):
        return True
    labels = item.get("labelIds")
    tabbed = isinstance(labels, list) and bool(GMAIL_CATEGORY_TABS.intersection(str(label) for label in labels))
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
