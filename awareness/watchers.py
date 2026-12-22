"""Built-in pull watchers as data: per app, which read-only tools form its change feed and where the
items, ids, cursor and summary fields sit in their responses.

Every tool named here must be on ``tools.connectors.read_allowlist.READ_ALLOWLIST`` (a hosted call to
anything else is refused by ``connector_read``). An MCP server gets the definition whose feed tool it
exposes under the same name, read-only marked like any other MCP read.

Outlook has no row yet: its change-feed tool slugs are not confirmed on the Portal listing.

A path is a tuple of steps: a key, ``"*"`` (every element of a list, flattened), or a mapping
(the first list element whose fields match it, e.g. a Gmail header by name). Placeholders in call
arguments: ``{cursor}``, ``{now}`` (tick start, RFC 3339), ``{horizon}`` (now + the app's window),
``{id}`` (the item id, detail calls only). An argument whose placeholder has no value is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional

__all__ = ["BODY_EXCERPT_CHARS", "DEFINITIONS", "Call", "CursorFrom", "WatcherDefinition", "path_get", "path_values"]

Path = tuple[Any, ...]


class CursorFrom(str, Enum):
    response = "response"      # the feed response carries the next cursor (Gmail historyId)
    tick_start = "tick_start"  # the tick's start time (Calendar updatedMin)
    max_item = "max_item"      # the largest value of an item field (Slack ts)


@dataclass(frozen=True)
class Call:
    tool: str
    args: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WatcherDefinition:
    app: str
    feed: Call                          # incremental: uses {cursor}
    items: Path                         # where the changed items sit in a feed response
    item_id: tuple[tuple[Path, ...], ...]  # parts joined with ":"; each part: candidate paths
    cursor_from: CursorFrom
    summary: Mapping[str, tuple[Path, ...]]   # field -> candidate paths, first non-empty wins
    cursor_path: Path = ()              # CursorFrom.response / max_item: where the cursor sits
    bootstrap: Optional[Call] = None    # first tick (no cursor): recent items instead of the feed
    bootstrap_items: Path = ()
    start_cursor: Optional[Call] = None # first tick: the call whose response holds the first cursor
    start_cursor_path: Path = ()
    detail: Optional[Call] = None       # per item, when the feed only names it: uses {id}
    detail_unless: str = ""             # skip the detail call for an item that already has this key
    next_page: Path = ()                # response path of the next page token
    page_arg: str = ""
    page_counter: Path = ()             # instead of a token: where {"page": n, "pages": m} sits
    window_days: int = 0                # {horizon} = now + window_days
    # Cursor safety when a tick cannot read everything (page or detail budget): each item's stamp in
    # feed order, read at ``item_stamp`` on the item or, with ``items_scope``, on the scope entry the
    # item sits in (``items`` is then relative to it). Ascending feeds move the cursor only to the last
    # stamp that was fully committed; ``newest_first`` feeds and feeds without stamps keep the cursor.
    items_scope: Path = ()
    item_stamp: Path = ()
    newest_first: bool = False
    # Authentication-Results authserv-ids written by the provider's own receiving servers: only their
    # verdict is kept (a sender can put any Authentication-Results header in their own mail).
    trusted_authserv: tuple[str, ...] = ()
    # Listing labels that settle an item is dropped exactly as its filter would after the detail read,
    # so the detail is never read (never one whose detail matters: Gmail's SENT mail says who matters,
    # and a bulk tab is kept for a reply in a thread, which only the headers show).
    skip_detail_labels: frozenset[str] = frozenset()
    # A search feed (``{query}`` in the feed args): its query, and whether it takes Slack's
    # ``before:<date>`` modifier, which lets a newest-first backlog resume from the oldest message it
    # read (a timestamp) instead of a page number that deletions shift.
    search_query: str = ""
    before_modifier: bool = False
    # When the item happened (epoch ms, epoch seconds or ISO 8601): on the first tick only items
    # newer than ``CATCH_UP`` are queued (``awareness.filters.caught_up``).
    item_time: tuple[Path, ...] = ()
    # A feed bounded to the window (Calendar's ``timeMax``) never lists an event moved past it, so a
    # meeting postponed out of the window would go unseen. Once the account has a cursor, this second
    # listing reads the items changed since its own cursor that now lie past the window (same ``items``
    # path and paging). It keeps its own cursor and, when a tick's pages run out, its own page token
    # with its query frozen (``awareness.pull._moved_out``); its items are only candidates, queued when
    # they moved out of the window (``filters.calendar_moved_out``).
    moved_out_feed: Optional[Call] = None
    # The window rolls forward each tick, and an event nobody edits never reaches an ``updatedMin``
    # feed: this listing reads the slice that entered the window since the last one (``{from}`` to
    # ``{horizon}``), only to note where those events are (no row, nothing told), so a later move of
    # one out of the window says where it was. Resumable like ``moved_out_feed``.
    window_slice_feed: Optional[Call] = None
    # The provider's own record of items deleted since ``{cursor}`` (same scope, stamps and paging as
    # ``feed``; the items at ``deleted_items``). A detail read answered "not found" skips its item
    # only when this record names it: the same answer for a whole mailbox (or any other 404) names
    # nothing, so the tick fails and keeps its cursor instead of skipping every detail.
    deleted_feed: Optional[Call] = None
    deleted_items: Path = ()


# How much of a mail's own text its summary keeps (``awareness.pull.body_excerpt``).
BODY_EXCERPT_CHARS = 1500

_GMAIL_ID = (("id",), ("messageId",), ("message_id",))
_GMAIL_SUMMARY = {
    "from": (("sender",), ("payload", "headers", {"name": "From"}, "value")),
    "subject": (("subject",), ("payload", "headers", {"name": "Subject"}, "value")),
    "snippet": (("snippet",), ("preview", "body")),
    "labels": (("labelIds",),),
    "thread": (("threadId",),),
    # The receiving server's verdict on the sender (the topmost Authentication-Results header, which
    # the provider adds); reduced to its DMARC passes, important_senders trusts an address only with one.
    "dmarc_pass": (("payload", "headers", {"name": "Authentication-Results"}, "value"),),
    # The message's own words (``awareness.pull.body_excerpt``: quoted history and signature cut,
    # at most BODY_EXCERPT_CHARS), so triage and the wake read the mail, not its 200-char snippet.
    "body_excerpt": (("messageText",), ("message_text",), ("text",)),
}

DEFINITIONS: Mapping[str, WatcherDefinition] = MappingProxyType({
    "gmail": WatcherDefinition(
        app="gmail",
        start_cursor=Call("GMAIL_GET_PROFILE", {"user_id": "me"}),
        start_cursor_path=("historyId",),
        bootstrap=Call("GMAIL_FETCH_EMAILS", {"user_id": "me", "max_results": 10, "label_ids": ["INBOX"],
                                              "include_payload": False}),
        bootstrap_items=("messages", "*"),
        feed=Call("GMAIL_LIST_HISTORY", {"user_id": "me", "start_history_id": "{cursor}",
                                         "history_types": ["messageAdded"], "max_results": 100}),
        items_scope=("history", "*"), item_stamp=("id",),
        items=("messagesAdded", "*", "message"),
        next_page=("nextPageToken",), page_arg="page_token",
        cursor_from=CursorFrom.response, cursor_path=("historyId",),
        # The full message: its headers (the sender check) and its text, cut to a body excerpt.
        detail=Call("GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID", {"user_id": "me", "message_id": "{id}",
                                                          "format": "full"}),
        detail_unless="messageText",
        deleted_feed=Call("GMAIL_LIST_HISTORY", {"user_id": "me", "start_history_id": "{cursor}",
                                                 "history_types": ["messageDeleted"], "max_results": 100}),
        deleted_items=("messagesDeleted", "*", "message"),
        skip_detail_labels=frozenset({"SPAM", "TRASH", "DRAFT"}),
        trusted_authserv=("mx.google.com",),
        item_time=(("internalDate",), ("messageTimestamp",), ("date",)),
        item_id=(_GMAIL_ID,),
        summary=_GMAIL_SUMMARY,
    ),
    "googlecalendar": WatcherDefinition(
        app="googlecalendar",
        feed=Call("GOOGLECALENDAR_EVENTS_LIST", {
            "calendarId": "primary", "updatedMin": "{cursor}", "timeMin": "{now}", "timeMax": "{horizon}",
            "singleEvents": True, "showDeleted": True, "maxResults": 100}),
        items=("items", "*"),
        next_page=("nextPageToken",), page_arg="pageToken",
        cursor_from=CursorFrom.tick_start,
        window_days=14,
        # Changed since its cursor and ending past the window: unexpanded (a recurring series is one
        # item, carrying ``recurrence``; a moved occurrence is its own exception item with the
        # occurrence's id and ``recurringEventId``), so the listing is as long as the edits, never
        # every future occurrence of every series.
        moved_out_feed=Call("GOOGLECALENDAR_EVENTS_LIST", {
            "calendarId": "primary", "updatedMin": "{cursor}", "timeMin": "{horizon}",
            "singleEvents": False, "maxResults": 100}),
        # Starting in [from, horizon): occurrences expanded (each is what a later move is judged by),
        # bounded by the slice the window rolled over since the last tick.
        window_slice_feed=Call("GOOGLECALENDAR_EVENTS_LIST", {
            "calendarId": "primary", "timeMin": "{from}", "timeMax": "{horizon}",
            "singleEvents": True, "maxResults": 100}),
        item_time=(("updated",),),
        # One row per revision: a later edit of the same event is a new change.
        item_id=((("id",),), (("updated",),)),
        summary={
            "title": (("summary",),),
            "start": (("start", "dateTime"), ("start", "date")),
            "organizer": (("organizer", "email"),),
            "status": (("status",),),
        },
    ),
    "slack": WatcherDefinition(
        app="slack",
        # "to:me" is Slack search's DMs-and-mentions view; the filter keeps only those two kinds.
        feed=Call("SLACK_SEARCH_MESSAGES", {"query": "{query}", "sort": "timestamp", "sort_dir": "desc",
                                            "count": 50}),
        search_query="to:me", before_modifier=True,
        items=("messages", "matches", "*"),
        page_arg="page", page_counter=("messages", "paging"), item_stamp=("ts",), newest_first=True,
        cursor_from=CursorFrom.max_item, cursor_path=("ts",),
        item_time=(("ts",),),
        item_id=((("channel", "id"),), (("ts",),)),
        summary={
            "from": (("username",), ("user",)),
            "user_id": (("user",),),
            "channel": (("channel", "name"),),
            "text": (("text",),),
        },
    ),
})


def _unwrap(value: Any) -> Any:
    """Hosted responses arrive wrapped in ``{"data": ...}`` (sometimes twice); MCP ones bare."""
    while isinstance(value, Mapping) and isinstance(value.get("data"), Mapping):
        value = value["data"]
    return value


def path_values(value: Any, path: Path) -> list[Any]:
    """Every value at ``path`` (``"*"`` fans out over lists)."""
    current = [_unwrap(value)]
    for step in path:
        nxt: list[Any] = []
        for node in current:
            if step == "*":
                nxt.extend(node if isinstance(node, list) else [])
            elif isinstance(step, Mapping):
                match = next((el for el in node if isinstance(el, Mapping)
                              and all(el.get(k) == v for k, v in step.items())), None) \
                    if isinstance(node, list) else None
                if match is not None:
                    nxt.append(match)
            elif isinstance(node, Mapping) and step in node:
                nxt.append(_unwrap(node[step]))
        current = nxt
    return current


def path_get(value: Any, path: Path) -> Any:
    found = path_values(value, path)
    return found[0] if found else None
