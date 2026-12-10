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

from awareness.watchers import WatcherDefinition, path_get

__all__ = ["CATCH_UP", "FILTERS", "GMAIL_BULK_TABS", "GMAIL_DROP_LABELS", "TickContext", "automated_mail", "caught_up",
           "rule_for"]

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


Rule = Callable[[Mapping[str, Any], TickContext], Optional[str]]

FILTERS: Mapping[str, Rule] = MappingProxyType({
    "gmail": _gmail,
    "googlecalendar": _calendar,
    "slack": _slack,
})


def _authored(definition: WatcherDefinition) -> Rule:
    """The rule of a watcher Hermes wrote: drop the user's own items (``skip_if``) and anything not
    changed since the last tick began (its cursor; the first tick's catch-up window is applied by the
    tick itself). An item with no readable time after the first tick is kept: the queue's
    ``(account, item_id)`` key makes a re-read of it free."""

    def rule(item: Mapping[str, Any], ctx: TickContext) -> Optional[str]:
        if any(path_get(item, path) == value for path, value in definition.skip_if):
            return None
        since = _parse_time(ctx.cursor, ctx.now.tzinfo) if ctx.cursor else None
        if since is not None and any(path_get(item, p) not in (None, "") for p in definition.item_time) \
                and not caught_up(item, definition.item_time, since):
            return None
        return definition.change_kind or "update"

    return rule


def rule_for(definition: WatcherDefinition) -> Rule:
    """The filter of ``definition``: its app's built-in rule, or the generic one for an authored watcher
    (whatever its app is called: an MCP server named ``slack`` does not get Slack's rule)."""
    return _authored(definition) if definition.authored else FILTERS[definition.app]
