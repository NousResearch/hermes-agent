"""One pull-watcher tick for one watched account, at zero model tokens.

Reads go through ``connector_read`` (the same read-only gate as ``hermes connectors call``), the
code filter decides what is queued, and ``queue.commit_tick`` stores the items and THEN the new
cursor in one transaction, so a failed tick never skips changes.
"""

from __future__ import annotations

import json
import logging
import re
import time
from itertools import pairwise
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Callable, Mapping, Optional, Sequence

from awareness.accounts import AccountGone, confirm_addressed, readable
from awareness.consent import WatchAccount
from awareness.filters import CATCH_UP, FILTERS, TickContext, automated_mail, calendar_moved_out, caught_up
from awareness.people_signals import sent_from_watcher
from awareness.queue import (EVENT_SORTED_IN_CODE, Change, EventRevision, commit_tick, delete_state, known_item_ids,
                             prune, read_cursor, read_state, record_event, resume_key, write_state)
from awareness.watchers import BODY_EXCERPT_CHARS, DEFINITIONS, Call, CursorFrom, WatcherDefinition, path_get, path_values
from cron.builtin_jobs import check_run
from hermes_time import now as _hermes_now
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest
from tools.connectors.reads import connector_read

__all__ = ["READ_OK", "NoFeed", "TickResult", "WatcherBroken", "account_reader", "definition_for", "detail_arguments",
           "event_revision", "last_read", "note_read", "run_watch_tick", "settled"]

logger = logging.getLogger(__name__)

_MAX_PAGES = 5
_MAX_DETAILS = 50


class WatcherBroken(Exception):
    """The tick could not read the account; ``failure`` keeps the read's class (sign-in vs other)."""

    def __init__(self, failure: Failure, message: str) -> None:
        super().__init__(message)
        self.failure = failure


READ_OK = "read_ok:"  # awareness_state: when a read of the account (key) last worked


def note_read(key: str) -> None:
    """Record that a read of watched account ``key`` just worked (per-account evidence for status)."""
    write_state(READ_OK + key, _hermes_now().isoformat())


def last_read(key: str) -> str:
    held = read_state(READ_OK + key)
    return held[0] if held is not None else ""


class NoFeed(WatcherBroken):
    """The account has no change feed Hermes can pull (an app without a built-in watcher, an MCP
    server exposing none of the feed tools): not broken, it is covered by the check-in instead
    (``awareness.checkin``)."""

    def __init__(self, message: str) -> None:
        super().__init__(Failure.refused, message)


@dataclass(frozen=True)
class TickResult:
    app: str
    seen: int
    queued: int
    filtered: int
    cursor: Optional[str]


@dataclass(frozen=True)
class _Reader:
    account: WatchAccount
    app: str

    def read(self, call: Call, values: Mapping[str, Optional[str]], extra: Optional[Mapping[str, Any]] = None) -> Any:
        check_run()
        mcp = self.account.mcp_server is not None
        request = ReadRequest(app=self.account.mcp_server if mcp else self.app, tool=call.tool,
                              arguments={**_fill(call.args, values), **(extra or {})},
                              account=self.account.account, mcp=mcp, connection_id=self.account.connection_id)
        try:
            response = connector_read(request, connect_mcp=True).get("response")
            # The read was pinned to the connection id (the gateway runs it on that account or refuses);
            # this also confirms, after every read, that the name still reaches it before anything is kept.
            confirm_addressed(self.account)
        except (ConnectorReadError, AccountGone) as exc:
            raise WatcherBroken(exc.failure, str(exc)) from exc
        note_read(self.account.key)
        return _mcp_feed_payload(response) if mcp else response


def _mcp_feed_payload(response: Any) -> Any:
    """Decode JSON returned as a FastMCP string only for feed extraction.

    Script callers keep the SDK's original structuredContent, including its result wrapper.
    """
    if isinstance(response, dict) and set(response) == {"result"} and isinstance(response["result"], str):
        try:
            payload = json.loads(response["result"])
        except (ValueError, RecursionError):
            return response
        if isinstance(payload, (dict, list)):
            return payload
    return response


def account_reader(account: WatchAccount) -> tuple[str, Callable[[str, Mapping[str, Any]], Any]]:
    """The account's app and a read of one of its tools through the watcher's own read path (the
    read-only gate, an MCP server connected under the job's profile), for ``awareness.people_signals``
    and a pushed change's event read. The account is resolved first (``awareness.accounts.readable``:
    its connection, on for this agent, addressed by a name that reaches only it), like a watcher tick."""
    try:
        account = readable(account)
    except AccountGone as exc:
        raise WatcherBroken(exc.failure, str(exc)) from exc
    definition = definition_for(account)
    reader = _Reader(account=account, app=definition.app)
    return definition.app, lambda tool, arguments: reader.read(Call(tool, dict(arguments)), {})


def _fill(args: Mapping[str, Any], values: Mapping[str, Optional[str]]) -> dict[str, Any]:
    filled: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
            value = values.get(value[1:-1])
            if value is None:
                continue
        filled[key] = value
    return filled


def definition_for(account: WatchAccount) -> WatcherDefinition:
    """The watcher definition reading the account's change feed; :class:`NoFeed` when it has none (an MCP
    server is connected first to tell)."""
    if account.app is not None:
        definition = DEFINITIONS.get(account.app)
        if definition is None:
            raise NoFeed(f"Hermes has no watcher for {account.app} yet.")
        return definition
    return _mcp_definition(str(account.mcp_server))


# How long a tick waits for an MCP server another thread of this process is still connecting.
_MCP_CONNECT_WAIT_SECONDS = 60.0


def _mcp_status(server: str) -> Optional[dict]:
    from tools.mcp import manager as mcp_manager

    return next((row for row in mcp_manager.get_mcp_status() if row.get("name") == server), None)


def _mcp_feed_definition(server: str) -> Optional[WatcherDefinition]:
    from tools.mcp.schema import mcp_prefixed_tool_name
    from tools.registry import registry

    return next((d for d in DEFINITIONS.values()
                 if registry.get_entry(mcp_prefixed_tool_name(server, d.feed.tool)) is not None), None)


def _mcp_definition(server: str) -> WatcherDefinition:
    """The definition whose feed tool this MCP server exposes, connecting the server under the job's
    profile first. ``discover_mcp_tools`` returns at once, connecting nothing, for a server another
    thread is still connecting (``connecting``): reading the registry right then found no feed tool
    and called a healthy server broken. So a connecting server is waited for, and a server that did
    not connect is a failed read (transient), never "has no feed tools" (a configuration problem)."""
    from tools.mcp import manager as mcp_manager

    status = _mcp_status(server)
    if status is None:
        raise WatcherBroken(Failure.refused, f"This profile has no MCP server called {server!r}.")
    deadline = time.monotonic() + _MCP_CONNECT_WAIT_SECONDS
    while True:
        if status.get("status") not in ("connected", "lazy", "connecting"):
            mcp_manager.discover_mcp_tools(allowed_mcp_names=[server])
        definition = _mcp_feed_definition(server)
        if definition is not None:
            return definition
        status = _mcp_status(server) or {}
        state = status.get("status")
        if state in ("connected", "lazy"):
            break
        if state != "connecting" or time.monotonic() > deadline:
            detail = f": {status['error']}" if status.get("error") else ""
            raise WatcherBroken(Failure.failed, f"MCP server {server!r} did not connect ({state}){detail}.")
        check_run()
        time.sleep(0.25)
    feeds = ", ".join(d.feed.tool for d in DEFINITIONS.values())
    raise NoFeed(f"MCP server {server!r} has none of the change-feed tools Hermes watches ({feeds}).")


@dataclass(frozen=True)
class _Listing:
    items: list[Mapping[str, Any]]  # feed order; each carries ``_stamp`` when the definition has stamps
    response: Any                   # the last page read
    complete: bool                  # False: the page budget ran out with pages left
    next_page: Optional[str] = None  # where the listing continues when not complete


def _page_items(definition: WatcherDefinition, response: Any, items_path: tuple, scoped: bool) -> list[Mapping[str, Any]]:
    if scoped and definition.items_scope:
        return [{**item, "_stamp": path_get(entry, definition.item_stamp)}
                for entry in path_values(response, definition.items_scope)
                for item in path_values(entry, items_path) if isinstance(item, Mapping)]
    return [{**item, "_stamp": path_get(item, definition.item_stamp)} if definition.item_stamp else item
            for item in path_values(response, items_path) if isinstance(item, Mapping)]


def _next_page(definition: WatcherDefinition, response: Any) -> Optional[str]:
    if definition.page_counter:
        paging = path_get(response, definition.page_counter)
        page, pages = (paging.get("page"), paging.get("pages")) if isinstance(paging, Mapping) else (None, None)
        return str(int(page) + 1) if isinstance(page, int) and isinstance(pages, int) and page < pages else None
    found = path_get(response, definition.next_page) if definition.next_page else None
    return str(found) if found else None


def _reached_cursor(definition: WatcherDefinition, items: list[Mapping[str, Any]], cursor: Optional[str]) -> bool:
    """A newest-first feed needs no older page once a page reaches back to the cursor."""
    return (definition.newest_first and cursor is not None
            and any(_as_number(str(item.get("_stamp") or "")) <= _as_number(cursor) for item in items))


def _fetch(reader: _Reader, call: Call, items_path: tuple, definition: WatcherDefinition,
           values: Mapping[str, Optional[str]], *, scoped: bool, page: Optional[str] = None) -> _Listing:
    """Pages of one listing call, up to ``_MAX_PAGES``, from ``page`` (a resumed backlog) or the first."""
    items: list[Mapping[str, Any]] = []
    response: Any = None
    for _ in range(_MAX_PAGES):
        extra = ({definition.page_arg: int(page) if definition.page_counter else page}
                 if page and definition.page_arg else None)
        response = reader.read(call, values, extra)
        page_items = _page_items(definition, response, items_path, scoped)
        items.extend(page_items)
        page = _next_page(definition, response)
        if not page or _reached_cursor(definition, page_items, values.get("cursor")):
            return _Listing(items, response, complete=True)
    return _Listing(items, response, complete=False, next_page=page)


def item_key(definition: WatcherDefinition, item: Mapping[str, Any]) -> Optional[str]:
    parts = []
    for candidates in definition.item_id:
        part = next((v for v in (path_get(item, path) for path in candidates) if v not in (None, "")), None)
        if part is None:
            return None
        parts.append(str(part))
    return ":".join(parts)


_DMARC_PASS = re.compile(r"\bdmarc=pass\b[^;]*\bheader\.from=([^\s;]+)", re.IGNORECASE)


def _dmarc_pass_domains(definition: WatcherDefinition, value: str) -> str:
    """The domains an Authentication-Results value records a DMARC pass for (comma-separated), kept
    only when the provider's own receiving server wrote it (its authserv-id leads the value), parsed
    from the full value before any length cut. Quoted values (``header.from="example.com"``) count."""
    authserv = value.split(";", 1)[0].strip().lower()
    if authserv not in definition.trusted_authserv:
        return ""
    return ",".join(domain.strip().strip('"').lower().rstrip(".") for domain in _DMARC_PASS.findall(value))


# Where a reply's quoted history starts, or a signature: everything from that line on is cut.
_QUOTE_START = re.compile(r"^(on .{4,200} wrote:|-{2,} ?original message ?-{2,}|_{8,}|from: .+|sent from my .+|-- ?)$",
                          re.IGNORECASE)


def body_excerpt(text: str) -> str:
    """The message's own new words: quoted lines (``>``), the quoted history after "On ... wrote:"
    or "Original Message", and the signature after "-- " cut; whitespace folded; at most
    ``BODY_EXCERPT_CHARS``, cut at a word with "…" so a reader knows it is not the whole message."""
    kept: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if _QUOTE_START.match(stripped):
            break
        if not stripped.startswith(">"):
            kept.append(stripped)
    folded = " ".join(" ".join(kept).split())
    if len(folded) <= BODY_EXCERPT_CHARS:
        return folded
    return folded[:BODY_EXCERPT_CHARS].rsplit(" ", 1)[0] + " …"


def event_revision(item: Mapping[str, Any], item_id: Optional[str], moved_out_of: str = "") -> Optional[EventRevision]:
    """A calendar item as this run saw it, for ``commit_tick(event_revisions=...)``, which decides in its
    own transaction whether it is stale and where a moved event was. ``item_id``: its row's key when
    the run queues it, None when it is only noted (filtered, or the first baseline). ``moved_out_of``:
    the window's end when its row is queued only if it moved out of the window (``calendar_moved_out``).
    None: no event id."""
    event_id = item.get("id")
    if not isinstance(event_id, str) or not event_id:
        return None
    start = path_get(item, ("start", "dateTime")) or path_get(item, ("start", "date"))
    return EventRevision(event_id=event_id, start=start if isinstance(start, str) else "",
                         updated=str(item.get("updated") or ""), cancelled=item.get("status") == "cancelled",
                         item_id=item_id, moved_out_of=moved_out_of if item_id else "")


def detail_arguments(definition: WatcherDefinition, item_id: str) -> dict[str, Any]:
    """The arguments of the definition's per-item detail read for ``item_id``."""
    return _fill(definition.detail.args, {"id": item_id}) if definition.detail else {}


def summarize(definition: WatcherDefinition, item: Mapping[str, Any]) -> dict[str, str]:
    """Short string fields, plus a bounded body excerpt: a summary is for triage and the wake, never a
    copy of the item."""
    summary: dict[str, str] = {}
    for name, candidates in definition.summary.items():
        value = next((v for v in (path_get(item, path) for path in candidates) if v not in (None, "", [])), None)
        if value is None:
            continue
        text = ",".join(map(str, value)) if isinstance(value, list) else str(value)
        if name == "dmarc_pass":
            text = _dmarc_pass_domains(definition, text)
        text = body_excerpt(text) if name == "body_excerpt" else text[:200]
        if text:
            summary[name] = text
    if definition.trusted_authserv and isinstance(path_get(item, ("payload", "headers")), list):
        # The headers were read, so the sender was checked: no pass is a failed check (an empty
        # dmarc_pass), which awareness.senders shows as an unverified sender. Unread headers record none.
        summary.setdefault("dmarc_pass", "")
    return summary


def settled(definition: WatcherDefinition, item: Mapping[str, Any]) -> bool:
    """Whether the listing alone already settles that the item is dropped, exactly as it would be after
    its detail read: a label in ``skip_detail_labels`` (Gmail: spam, trash, a draft). Such an item
    costs no detail read and none of the tick's detail budget."""
    labels = item.get("labelIds")
    return bool(definition.skip_detail_labels) and isinstance(labels, list) and \
        bool(definition.skip_detail_labels.intersection(str(label) for label in labels))


def _with_details(reader: _Reader, definition: WatcherDefinition, account: str, items: list[Mapping[str, Any]],
                  values: Mapping[str, Optional[str]]) -> tuple[list[Mapping[str, Any]], int]:
    """Items with their detail read, and how many leading items were handled: an item already queued
    needs no detail call (a re-read backlog costs nothing), at most ``_MAX_DETAILS`` new ones are read,
    and the items after that cut are left for the next tick."""
    if definition.detail is None:
        return items, len(items)
    known = known_item_ids(account, [i for i in (item_key(definition, item) for item in items) if i])
    detailed: list[Mapping[str, Any]] = []
    reads = 0
    for index, item in enumerate(items):
        item_id = item_key(definition, item)
        if definition.detail_unless in item or item_id is None or item_id in known or settled(definition, item):
            detailed.append(item)
            continue
        if reads == _MAX_DETAILS:
            return detailed, index
        reads += 1
        response = reader.read(definition.detail, {**values, "id": item_id})
        body = path_get(response, ())
        detailed.append({**item, **body} if isinstance(body, Mapping) else item)
    return detailed, len(items)


def _partial_cursor(definition: WatcherDefinition, items: list[Mapping[str, Any]], handled: int,
                    cursor: Optional[str]) -> Optional[str]:
    """The cursor after a tick that could not handle everything it should have: an ascending feed
    moves to the last stamp whose items were all committed; anything else keeps its cursor, so the
    next tick reads the rest again (already-queued items are skipped for free)."""
    if definition.newest_first or not definition.item_stamp:
        return cursor
    stamps = [str(item.get("_stamp") or "") for item in items[:handled]]
    if handled < len(items):
        cut = str(items[handled].get("_stamp") or "")
        stamps = [stamp for stamp in stamps if _as_number(stamp) < _as_number(cut)]
    stamps = [stamp for stamp in stamps if stamp] + ([cursor] if cursor else [])
    return max(stamps, key=_as_number) if stamps else cursor


def _next_cursor(definition: WatcherDefinition, response: Any, items: list[Mapping[str, Any]],
                 cursor: Optional[str], tick_start: str) -> Optional[str]:
    if definition.cursor_from is CursorFrom.tick_start:
        return tick_start
    if definition.cursor_from is CursorFrom.response:
        found = path_get(response, definition.cursor_path)
        return str(found) if found not in (None, "") else cursor
    stamps = [str(path_get(item, definition.cursor_path) or "") for item in items]
    stamps = [s for s in stamps if s] + ([cursor] if cursor else [])
    return max(stamps, key=_as_number) if stamps else None


def _as_number(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return 0.0


@dataclass(frozen=True)
class _Backlog:
    """A listing bigger than one tick's page budget, read across ticks: the next tick continues at
    ``page`` with the query ``values`` the backlog started with (page tokens belong to their query),
    and ``high`` is the newest stamp seen so far. Only for feeds whose cursor cannot move part way
    (newest-first, or moved to the tick's start); an ascending feed moves its cursor instead."""

    page: str
    values: dict[str, Optional[str]]
    high: Optional[str] = None
    # A search feed with a date modifier resumes from ``low``, the oldest stamp it read, not from
    # ``page``; ``stalled`` marks a tick whose whole budget went to the anchor day's newer messages,
    # after which the next tick continues by page within that day.
    low: Optional[str] = None
    stalled: bool = False

    @classmethod
    def load(cls, account: str) -> Optional[_Backlog]:
        stored = read_state(resume_key(account))
        if stored is None:
            return None
        raw = json.loads(stored[0])
        return cls(page=str(raw["page"]), values=dict(raw["values"]), high=raw.get("high"), low=raw.get("low"),
                   stalled=bool(raw.get("stalled")))

    def save(self, account: str) -> None:
        write_state(resume_key(account), json.dumps({"page": self.page, "values": self.values, "high": self.high,
                                                     "low": self.low, "stalled": self.stalled}))


def _anchored(definition: WatcherDefinition, backlog: Optional[_Backlog],
              values: dict[str, Optional[str]]) -> tuple[dict[str, Optional[str]], Optional[str]]:
    """The query values and first page of this tick. A resumed search backlog asks only for messages
    before the day after its oldest read one (``before:`` is exclusive and day-grained, so two days
    keep the anchor day whatever the workspace's time zone) and starts at page 1: deleting messages
    it already read cannot move an unread one past it. Messages of the anchor day it already read
    come again and are deduplicated."""
    if backlog is None:
        return values, None
    if not (definition.before_modifier and backlog.low):
        return values, backlog.page
    day = datetime.fromtimestamp(_as_number(backlog.low), UTC).date() + timedelta(days=2)
    anchored = {**values, "query": f"{definition.search_query} before:{day.isoformat()}"}
    return anchored, backlog.page if backlog.stalled else None


def _resumable(definition: WatcherDefinition) -> bool:
    return definition.newest_first or not definition.item_stamp


def _resume_page(definition: WatcherDefinition, next_page: str) -> str:
    """Where the next tick resumes. A numbered page of a live search shifts when results are deleted
    (an unread message moves onto a page already read), so it resumes one page early: the overlap
    is re-read (deduplicated) and up to a page of deletions between ticks skips nothing. An opaque
    page token belongs to its query snapshot and resumes as given."""
    if definition.page_counter:
        return str(max(1, int(next_page) - 1))
    return next_page


def _lowest(stamps: list[Optional[str]]) -> Optional[str]:
    present = [s for s in stamps if s]
    return min(present, key=_as_number) if present else None


def _highest(stamps: list[Optional[str]]) -> Optional[str]:
    present = [s for s in stamps if s]
    return max(present, key=_as_number) if present else None


def _when(stamp: str) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


@dataclass(frozen=True)
class _MovedOut:
    """The moved-out listing of one tick (``WatcherDefinition.moved_out_feed``): its items not already
    in the window's listing, and the cursor it allows (None: no limit, it was read to the end)."""

    items: list[Mapping[str, Any]]
    limit: Optional[str] = None


def _moved_out(reader: _Reader, definition: WatcherDefinition, account: str, values: Mapping[str, Optional[str]],
               listed: set[str]) -> _MovedOut:
    """Read the items changed since the cursor that now lie past the window. Only with a cursor: the
    first tick reads the window alone (``updatedMin`` would be dropped and the listing unbounded). A
    listing cut by the page or detail budget limits the cursor to its last stamp read in full when its
    stamps came in ascending order (the request's ``orderBy``), else to the cursor itself: what was not
    read is read on a later tick, never skipped."""
    cursor = values.get("cursor")
    if definition.moved_out_feed is None or not cursor:
        return _MovedOut([])
    listing = _fetch(reader, definition.moved_out_feed, definition.items, definition, values, scoped=True)
    items, handled = _with_details(reader, definition, account, listing.items, values)
    items = items[:handled]
    fresh = [item for item in items if item_key(definition, item) not in listed]
    if listing.complete and handled == len(listing.items):
        return _MovedOut(fresh)
    read = [_when(str(path_get(item, definition.moved_out_stamp) or "")) for item in items]
    stamps = [s for s in read if s is not None]
    ascending = len(stamps) == len(read) and all(a <= b for a, b in pairwise(stamps))
    floor = _when(cursor)
    if not (ascending and stamps and floor is not None and stamps[-1] > floor):
        return _MovedOut(fresh, cursor)
    # Inclusive (``updatedMin``): the items at the last stamp are read again, and deduplicated.
    return _MovedOut(fresh, stamps[-1].isoformat())


def _moved_out_candidates(definition: WatcherDefinition, beyond: list[Mapping[str, Any]], ctx: TickContext,
                          changes: dict[str, Change], moved_out: dict[str, str]) -> list[Mapping[str, Any]]:
    """Add the moved-out listing's candidates to ``changes``/``moved_out`` and return them. Past the
    window only a move out of it may be queued (judged where the rows commit); anything else there (a
    series' master, an event never upcoming) is dropped and counted as filtered."""
    candidates = []
    for item in beyond:
        item_id = item_key(definition, item)
        if item_id and item_id not in changes and (out := calendar_moved_out(item, ctx)):
            changes[item_id] = Change(app=definition.app, item_id=item_id, kind="event", summary=summarize(definition, item))
            moved_out[item_id] = out
            candidates.append(item)
    return candidates


def _earlier(cursor: Optional[str], limit: Optional[str]) -> Optional[str]:
    if limit is None or cursor is None:
        return cursor if limit is None else limit
    a, b = _when(cursor), _when(limit)
    return limit if a is None or b is None or b < a else cursor


def run_watch_tick(account: WatchAccount, *, now: Optional[datetime] = None) -> TickResult:
    """Read the account's changes since its cursor, filter them, queue them, advance the cursor."""
    definition = definition_for(account)
    reader = _Reader(account=account, app=definition.app)
    started = now or _hermes_now()
    tick_start = started.isoformat(timespec="seconds")
    cursor = read_cursor(account.key)
    # A backlog saved before the first cursor (a new watch whose first listing ran out of pages) resumes
    # too; only a feed whose first tick is a bootstrap listing never saves one.
    backlog = _Backlog.load(account.key) if cursor is not None or definition.bootstrap is None else None
    values: dict[str, Optional[str]] = backlog.values if backlog else {
        "cursor": cursor, "now": tick_start, "query": definition.search_query or None,
        "horizon": (started + timedelta(days=definition.window_days)).isoformat(timespec="seconds"),
    }
    query_values, first_page = _anchored(definition, backlog, values)
    start_response: Any = None
    if cursor is None and definition.start_cursor is not None:
        start_response = reader.read(definition.start_cursor, values)
    if cursor is None and definition.bootstrap is not None:
        listing = _fetch(reader, definition.bootstrap, definition.bootstrap_items, definition, values, scoped=False)
    else:
        listing = _fetch(reader, definition.feed, definition.items, definition, query_values, scoped=True,
                         page=first_page)
    items, handled = _with_details(reader, definition, account.key, listing.items, values)
    beyond = _moved_out(reader, definition, account.key, values,
                        {key for key in (item_key(definition, item) for item in items) if key})
    if definition.app == "gmail":
        sent_from_watcher(items, started)  # the user's own mail is never queued, but says who matters
    complete = listing.complete and handled == len(listing.items)
    rule = FILTERS[definition.app]
    ctx = TickContext(now=started, window_days=definition.window_days, cursor=cursor)
    # The first tick of a new watch is a baseline: its cursor is the watermark at the newest existing
    # item, and of what already exists only the last CATCH_UP is new; older mail never wakes anyone.
    # The cutoff rides in the saved backlog, so a first scan longer than one tick keeps it to the end.
    if cursor is None and backlog is None:
        values["catch_up"] = (started - CATCH_UP).isoformat()
    catch_up_since = datetime.fromisoformat(str(values["catch_up"])) if cursor is None and values.get("catch_up") else None
    changes: dict[str, Change] = {}
    moved_out: dict[str, str] = {}  # item id -> window end: queued only if it moved out of the window
    automated = 0
    for item in items:
        item_id = item_key(definition, item)
        if catch_up_since is not None and not caught_up(item, definition.item_time, catch_up_since):
            continue
        kind = rule(item, ctx) if item_id else None
        automated += bool(item_id and not kind and definition.app == "gmail" and automated_mail(item))
        if item_id and not kind and definition.app == "googlecalendar" and (out := calendar_moved_out(item, ctx)):
            kind, moved_out[item_id] = "event", out
        if item_id and kind:
            changes[item_id] = Change(app=definition.app, item_id=item_id, kind=kind, summary=summarize(definition, item))
    noted = [*items, *_moved_out_candidates(definition, beyond.items, ctx, changes, moved_out)]
    # Every listed event is noted, queued or not (filtered, the first baseline's older ones), so a later
    # move can say where it was; commit_tick judges stale revisions and moves in its transaction.
    revisions: list[EventRevision] = []
    if definition.app == "googlecalendar":
        for item in noted:
            item_id = item_key(definition, item)
            if (revision := event_revision(item, item_id if item_id in changes else None,
                                           moved_out.get(item_id or "", ""))) is not None:
                revisions.append(revision)
    high = _highest([backlog.high if backlog else None, *(str(i.get("_stamp") or "") for i in listing.items)])
    resume: Optional[_Backlog] = None
    if start_response is not None:
        found = path_get(start_response, definition.start_cursor_path)
        new_cursor = str(found) if found not in (None, "") else None
    elif complete:
        # A finished backlog ends where it began (its own tick start) or at its newest item.
        new_cursor = _next_cursor(definition, listing.response, items, cursor, str(values["now"]))
        if backlog and high and definition.cursor_from is CursorFrom.max_item:
            new_cursor = _highest([new_cursor, high])
    elif listing.next_page and handled == len(listing.items) and _resumable(definition):
        low = _lowest([backlog.low if backlog else None, *(str(i.get("_stamp") or "") for i in listing.items)])
        # No older message this tick: the anchor day alone filled the budget; continue it by page.
        stalled = bool(backlog and backlog.low and low == backlog.low)
        page = _resume_page(definition, listing.next_page)
        new_cursor, resume = cursor, _Backlog(page=page, values=dict(values), high=high, low=low, stalled=stalled)
    else:
        new_cursor = _partial_cursor(definition, listing.items, handled, cursor)
    new_cursor = _earlier(new_cursor, beyond.limit)
    check_run()
    queued = commit_tick(account.key, list(changes.values()), new_cursor, event_revisions=revisions)
    # A moved-out candidate counts as kept only when its row exists (commit_tick drops one that never
    # was upcoming); everything else seen and not changed was filtered.
    seen = len(items) + len(beyond.items)
    kept = len(changes) - len(moved_out) + len(known_item_ids(account.key, list(moved_out)))
    filtered = seen - kept
    # Saved only after the items are committed: a crash in between re-reads them, never skips them.
    if resume is not None:
        resume.save(account.key)
    elif backlog is not None:
        delete_state(resume_key(account.key))
    record_event("tick", account=account.key, items=seen, filtered=filtered)
    if automated:  # clear machine mail sorted without a model call: counts among the items sorted
        record_event(EVENT_SORTED_IN_CODE, account=account.key, items=automated)
    prune(tick_start)
    logger.info("Watcher %s: %d seen, %d new, %d filtered, cursor %s%s", account.key, seen, queued,
                filtered, new_cursor, f", resumes at page {resume.page}" if resume else "")
    return TickResult(app=definition.app, seen=seen, queued=queued, filtered=filtered, cursor=new_cursor)
