"""One pull-watcher tick for one watched account, at zero model tokens.

Reads go through ``connector_read`` (the same read-only gate as ``hermes connectors call``), the
code filter decides what is queued, and ``queue.commit_tick`` stores the items and THEN the new
cursor in one transaction, so a failed tick never skips changes.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from approval.context import unattended_call
from awareness.accounts import AccountGone, confirm_addressed, readable
from awareness.calendar_listings import EXPIRED, SideListings, SideRead, frozen_horizon, moved_out_changes, read_side_listings
from awareness.consent import WatchAccount, watch_change_lock, watched_accounts
from awareness.filters import CATCH_UP, FILTERS, TickContext, automated_mail, calendar_at_commit, caught_up
from awareness.people_signals import sent_from_watcher
from awareness.queue import (EVENT_SORTED_IN_CODE, Change, EventRevision, commit_tick,
                             detail_progress_key, known_item_ids, prune, read_cursor, read_state, record_event, resume_key, watch_generation,
                             write_state)
from awareness.queue import transaction
from awareness.watchers import BODY_EXCERPT_CHARS, DEFINITIONS, Call, CursorFrom, WatcherDefinition, path_get, path_values
from cron.builtin_jobs import builtin_script, check_run
from hermes_time import now as _hermes_now
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest
from tools.connectors.reads import connector_read
from tools.mcp.policy import read_only_call

__all__ = ["READ_OK", "NoFeed", "TickResult", "WatchEnded", "WatchPaused", "WatcherBroken", "account_reader",
           "connect_unattended", "current_watch", "cursor_expired", "definition_for", "detail_arguments", "event_revision",
           "last_read", "missing_item", "note_read", "paused", "run_watch_tick", "settled"]

logger = logging.getLogger(__name__)

_MAX_PAGES = 5
_MAX_DETAILS = 50


class WatcherBroken(Exception):
    """The tick could not read the account; ``failure`` keeps the read's class (sign-in vs other)."""

    def __init__(self, failure: Failure, message: str) -> None:
        super().__init__(message)
        self.failure = failure


# The provider's own reason for a read that can never work as asked; the vendor's error text reaches
# Hermes inside the failed read's message (a hosted ``PROVIDER_ERROR``, an MCP tool's error). Only a
# failed read (never a refusal or a sign-in) carrying exactly these reasons counts: anything else,
# a gateway's own 404 or an outage included, stays a temporary failure retried next tick.
_CURSOR_EXPIRED = re.compile(r"\bupdatedMinTooLongAgo\b|minimum modification time lies too far in the past")
_NOT_FOUND = re.compile(r"\bnotFound\b|Requested entity was not found")


def cursor_expired(exc: BaseException) -> bool:
    """Google Calendar refused an ``updatedMin`` older than the changes it keeps (410
    ``updatedMinTooLongAgo``): asking again with the same cursor can never work."""
    return getattr(exc, "failure", None) is Failure.failed and bool(_CURSOR_EXPIRED.search(str(exc)))


def missing_item(exc: BaseException) -> bool:
    """The provider confirmed the item asked for does not exist (Google's 404 ``notFound``): a
    message deleted after its listing named it. Asking again can never work."""
    return getattr(exc, "failure", None) is Failure.failed and bool(_NOT_FOUND.search(str(exc)))


READ_OK = "read_ok:"  # awareness_state: when a read of the account (key) last worked


def paused(key: str) -> bool:
    """Whether the user paused (or disabled) the watcher job of ``key``: the switch for every background
    read of the account. An account with no watcher job (a direct call, a test) is not paused; a manual
    run (``cron.jobs.trigger_job``) re-enables the job, so it reads. Checked before every read, so it
    reads the job records alone (``load_jobs``, never the run history ``list_jobs`` adds) and matches
    this account's job by its exact script, as ``watch_jobs.stopped_watches`` judges a job. Local only."""
    from cron.jobs import effective_job_state, load_jobs  # health: allow PLC0415 -- cron.jobs is heavy; loaded only when a run reads

    from awareness.watch_jobs import WATCH_RUNNER  # health: allow PLC0415 -- awareness.watch_jobs imports this module

    script = builtin_script(WATCH_RUNNER, key)
    return any(job.get("script") == script and (not job.get("enabled", True) or effective_job_state(job) == "paused")
               for job in load_jobs())


def watcher_runs(key: str) -> bool:
    """Whether the watcher job of ``key`` exists and is neither disabled nor paused, judged like
    :func:`paused` (job records alone, matched by exact script). Unlike :func:`paused`, a missing job
    counts against: a stop removes it, so a reader outside that job (the people rebuild, run by the
    shared Awareness job) learns of the stop from it. Local only."""
    from cron.jobs import effective_job_state, load_jobs  # health: allow PLC0415 -- cron.jobs is heavy; loaded only when a run reads

    from awareness.watch_jobs import WATCH_RUNNER  # health: allow PLC0415 -- awareness.watch_jobs imports this module

    script = builtin_script(WATCH_RUNNER, key)
    return any(job.get("script") == script and job.get("enabled", True) and effective_job_state(job) != "paused"
               for job in load_jobs())


@contextmanager
def current_watch(key: str, generation: Optional[str]) -> Iterator[bool]:
    """Whether the watch of ``key`` a run began in (``generation``: ``queue.watch_generation`` read
    before its first read) is still the current one: consent still held, no stop's cleanup since, and
    its watcher not paused (:func:`paused`). Held under ``watch_change_lock`` (the lock every stop and
    watch changes under), so a run writes what it read for an account only inside the block and only
    when this is True: a stop or a pause, or a stop and a new watch, landing while it read from the
    network is never written over. Local only."""
    with watch_change_lock():
        yield (any(a.key == key for a in watched_accounts()) and watch_generation(key) == generation
               and not paused(key))


_NOW: Any = object()  # ``note_read``'s generation when the caller captured none: the watch as it is now


def note_read(key: str, generation: Optional[str] = _NOW) -> None:
    """Record that a read of watched account ``key`` just worked (per-account evidence for status),
    unless the watch the read began in (``generation``, read before it) has ended since
    (:func:`current_watch`). A read that captured none is kept only while the account is watched."""
    if generation is _NOW:
        generation = watch_generation(key)
    with current_watch(key, generation) as current:
        if current:
            write_state(READ_OK + key, _hermes_now().isoformat())


def last_read(key: str) -> str:
    held = read_state(READ_OK + key)
    return held[0] if held is not None else ""


class WatchPaused(WatcherBroken):
    """The user paused the account's watcher while a run read it: nothing more is read or kept. Not
    broken: :func:`run_watch_tick` ends the tick quietly; other readers treat it as a skipped read."""

    def __init__(self, key: str, app: str) -> None:
        super().__init__(Failure.refused, f"Watcher for {key} was paused.")
        self.app = app  # the app the run already resolved: ending the tick resolves nothing again


class WatchEnded(WatchPaused):
    """A reader run outside the account's own watcher job (``account_reader(live=True)``) found, before
    a read, the watch it began in gone: consent withdrawn, the watch ended (a stop, also one watched
    again since) or its watcher job removed, disabled or paused. Nothing more is read of the account;
    handled wherever a pause is."""

    def __init__(self, key: str, app: str) -> None:
        super().__init__(key, app)
        self.args = (f"The watch of {key} ended.",)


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
    generation: Optional[str]  # the watch the reads belong to (``queue.watch_generation``), read first
    # The watched key whose watch every read rechecks first (``account_reader(live=True)``): set for a
    # reader outside the account's own watcher job, which a stop removing that job cancels nothing of.
    live_key: Optional[str] = None

    def read(self, call: Call, values: Mapping[str, Optional[str]], extra: Optional[Mapping[str, Any]] = None) -> Any:
        check_run()
        if self.live_key is not None and not self._live(self.live_key):
            raise WatchEnded(self.live_key, self.app)
        if paused(self.account.key):  # paused since the run began: no further read of the account
            raise WatchPaused(self.account.key, self.app)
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
        note_read(self.account.key, self.generation)
        return _mcp_feed_payload(response) if mcp else response

    def _live(self, key: str) -> bool:
        """Consent still held, the watch the reads began in still the current one, its watcher running."""
        with watch_change_lock():
            return (any(a.key == key for a in watched_accounts()) and watch_generation(key) == self.generation
                    and watcher_runs(key))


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


def account_reader(account: WatchAccount, generation: Optional[str] = _NOW, *, live: bool = False
                   ) -> tuple[str, Callable[[str, Mapping[str, Any]], Any]]:
    """The account's app and a read of one of its tools through the watcher's own read path (the
    read-only gate, an MCP server connected under the job's profile), for ``awareness.people_signals``
    and a pushed change's event read. The account is resolved first (``awareness.accounts.readable``:
    its connection, on for this agent, addressed by a name that reaches only it), like a watcher tick.
    ``generation``: the watch the reads belong to (:func:`current_watch`), when the caller captured it
    earlier than this; else the watch as it is now. ``live``: for a reader outside the account's own
    watcher job, every read first rechecks consent, that watch and the watcher job itself, raising
    :class:`WatchEnded` once any is gone (a stop removing the job cancels nothing such a reader runs)."""
    key = account.key
    try:
        account = readable(account)
    except AccountGone as exc:
        raise WatcherBroken(exc.failure, str(exc)) from exc
    definition = definition_for(account)
    if generation is _NOW:
        generation = watch_generation(account.key)
    reader = _Reader(account=account, app=definition.app, generation=generation, live_key=key if live else None)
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


def connect_unattended(server: str) -> None:
    """Connect MCP ``server`` for a watch. Nobody is there to answer, whatever chat or terminal started
    it, so for the whole connect and discovery: an approval or the server's own question is refused, its
    sampling reaches no model, and an OAuth sign-in fails instead of opening a browser."""
    from tools.mcp import manager as mcp_manager
    from tools.mcp.auth import suppress_interactive_oauth

    with unattended_call(), suppress_interactive_oauth(), read_only_call(server):
        mcp_manager.discover_mcp_tools(allowed_mcp_names=[server])


def _mcp_definition(server: str) -> WatcherDefinition:
    """The definition whose feed tool this MCP server exposes, connecting the server under the job's
    profile first. ``discover_mcp_tools`` returns at once, connecting nothing, for a server another
    thread is still connecting (``connecting``): reading the registry right then found no feed tool
    and called a healthy server broken. So a connecting server is waited for, and a server that did
    not connect is a failed read (transient), never "has no feed tools" (a configuration problem)."""
    status = _mcp_status(server)
    if status is None:
        raise WatcherBroken(Failure.refused, f"This profile has no MCP server called {server!r}.")
    deadline = time.monotonic() + _MCP_CONNECT_WAIT_SECONDS
    while True:
        if status.get("status") not in ("connected", "lazy", "connecting"):
            connect_unattended(server)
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


def event_revision(item: Mapping[str, Any], item_id: Optional[str], moved_out_of: str = "",
                   cancelled_within: str = "") -> Optional[EventRevision]:
    """A calendar item as this run saw it, for ``commit_tick(event_revisions=...)``, which decides in its
    own transaction whether it is stale and where a moved event was. ``item_id``: its row's key when
    the run queues it, None when it is only noted (filtered, or the first baseline). ``moved_out_of``:
    the window's end when its row is queued only if it moved out of the window (``calendar_moved_out``);
    ``cancelled_within``: the window's end when it is a cancellation listed without its start, queued
    only if where it was is upcoming inside the window (``calendar_cancelled_slot``). None: no event id."""
    event_id = item.get("id")
    if not isinstance(event_id, str) or not event_id:
        return None
    start = path_get(item, ("start", "dateTime")) or path_get(item, ("start", "date"))
    original = path_get(item, ("originalStartTime", "dateTime")) or path_get(item, ("originalStartTime", "date"))
    series = item.get("recurringEventId")
    title = item.get("summary")
    return EventRevision(own=_ownership(item), event_id=event_id, start=start if isinstance(start, str) else "",
                         series=series if isinstance(series, str) else "",
                         recurring=bool(item.get("recurrence")) and not series,
                         original_start=original if isinstance(original, str) else "",
                         updated=str(item.get("updated") or ""), cancelled=item.get("status") == "cancelled",
                         item_id=item_id, moved_out_of=moved_out_of if item_id else "",
                         cancelled_within=cancelled_within if item_id else "",
                         title=title.strip() if isinstance(title, str) else "")


def _ownership(item: Mapping[str, Any]) -> Optional[bool]:
    """Whether the user organizes the event, as the item says: True (its organizer or creator is the
    user), False (it names another), None (it says nothing, as a cancellation stub may not)."""
    if path_get(item, ("organizer", "self")) is True or path_get(item, ("creator", "self")) is True:
        return True
    return False if isinstance(item.get("organizer"), Mapping) or isinstance(item.get("creator"), Mapping) else None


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


@dataclass
class _DeletionProof:
    """Where a tick's proof of deletions stands (:func:`_with_details`). ``resume``: the message an
    earlier tick at this cursor and watch could not prove yet, and how far it read the deletion record
    since the cursor without finding it, so this tick reads on from there. ``left``: the same for the
    next tick, set when this tick's pages ran out before the record named the message it was cut at."""

    resume: Optional[tuple[str, str]] = None  # (item id, the record's stamp read through)
    left: Optional[tuple[str, str]] = None


@dataclass(frozen=True)
class _Deleted:
    """One bounded read of the deletion record (:func:`_deleted_since`)."""

    ids: frozenset[str]
    complete: bool               # read to its end: an id it does not name was not deleted since ``start``
    through: Optional[str]       # the newest stamp read, where a cut-short read goes on next tick
    for_item: Optional[str]      # the message a resumed read began past the cursor for, or None


def _with_details(reader: _Reader, definition: WatcherDefinition, account: str, items: list[Mapping[str, Any]],
                  values: Mapping[str, Optional[str]], proof: Optional[_DeletionProof] = None
                  ) -> tuple[list[Mapping[str, Any]], int]:
    """Items with their detail read, and how many leading items were handled: an item already queued
    needs no detail call (a re-read backlog costs nothing), at most ``_MAX_DETAILS`` new ones are read,
    and the items after that cut are left for the next tick. A detail answered "not found" is skipped
    only when the deletion record names it; when that record (read once a tick, at most ``_MAX_PAGES``)
    runs out of pages first, the tick is cut at the item instead, and ``proof.left`` says where the
    next tick reads on."""
    if definition.detail is None:
        return items, len(items)
    proof = proof if proof is not None else _DeletionProof()
    known = known_item_ids(account, [i for i in (item_key(definition, item) for item in items) if i])
    detailed: list[Mapping[str, Any]] = []
    reads = 0
    deleted: Optional[_Deleted] = None
    for index, item in enumerate(items):
        item_id = item_key(definition, item)
        if definition.detail_unless in item or item_id is None or item_id in known or settled(definition, item):
            detailed.append(item)
            continue
        if reads == _MAX_DETAILS:
            return detailed, index
        reads += 1
        try:
            response = reader.read(definition.detail, {**values, "id": item_id})
        except WatcherBroken as exc:
            if not missing_item(exc):
                raise  # a temporary failure: the tick fails and its cursor stays for the retry
            if deleted is None:
                resume = proof.resume if proof.resume and proof.resume[0] == item_id else None
                deleted = _deleted_since(reader, definition, values, resume)
            if item_id not in deleted.ids:
                # Only a read from the cursor, or the one resumed for this very item, covers it.
                covered = deleted.for_item in (None, item_id)
                if covered and deleted.complete:
                    raise  # "not found" with no deletion on record (a whole mailbox's 404): nothing is skipped
                # Not proven either way within this tick's pages: cut here, skip nothing, read on next tick.
                if covered and deleted.through:
                    proof.left = (item_id, deleted.through)
                logger.info("Watcher %s: %s not found and not yet in the deletion record read so far; "
                            "proving it next tick", account, item_id)
                return detailed, index
            # Deleted since the listing named it: handled history (nothing left to tell), so a later
            # tick never asks for it again and the mail after it still arrives.
            logger.info("Watcher %s: %s no longer exists; nothing to read", account, item_id)
            continue
        body = path_get(response, ())
        detailed.append({**item, **body} if isinstance(body, Mapping) else item)
    return detailed, len(items)


def _deleted_since(reader: _Reader, definition: WatcherDefinition, values: Mapping[str, Optional[str]],
                   resume: Optional[tuple[str, str]] = None) -> _Deleted:
    """The ids the provider records as deleted since the tick's cursor (``deleted_feed``), read once,
    after a detail read answered "not found", at most ``_MAX_PAGES`` pages. ``resume`` (an item and the
    stamp an earlier tick read the record through for it) starts past that stamp instead: what lies
    before it was read and does not name that item. With no cursor, no such record, or a record that
    could not be read, nothing counts as deleted and the read is complete: the tick fails, keeps its
    cursor and lists again."""
    cursor = values.get("cursor")
    nothing = _Deleted(ids=frozenset(), complete=True, through=None, for_item=None)
    if definition.deleted_feed is None or not cursor:
        return nothing
    start, for_item = str(cursor), None
    if resume is not None and _as_number(resume[1]) > _as_number(str(cursor)):
        start, for_item = resume[1], resume[0]
    try:
        listing = _fetch(reader, definition.deleted_feed, definition.deleted_items, definition,
                         {**values, "cursor": start}, scoped=True)
    except WatchPaused:
        raise
    except WatcherBroken as exc:
        logger.info("Watcher %s: the deletion record could not be read: %s", reader.account.key, exc)
        return nothing
    ids = frozenset(key for key in (item_key(definition, item) for item in listing.items) if key)
    through = _highest([start, *(str(item.get("_stamp") or "") for item in listing.items)])
    return _Deleted(ids=ids, complete=listing.complete, through=through, for_item=for_item)


@dataclass(frozen=True)
class _Rebaseline:
    """The feed's cursor (Gmail's ``startHistoryId``) is older than the history the provider keeps: the
    tick starts over the way a new watch does, from ``start_response`` (the provider's current cursor)
    and the recent window of the bootstrap listing, and the span from ``since`` (when the old cursor
    was saved) to ``until`` (the restart) is recorded for the user (``queue.note_coverage_gap``): the
    bootstrap reads only a few of the newest inbox mails, so even the recent window may miss some."""

    start_response: Any
    bootstrap: Call
    since: str
    until: str


def _cursor_saved_at(account: str) -> str:
    with transaction() as conn:
        row = conn.execute("SELECT updated_at FROM awareness_cursors WHERE account=?", (account,)).fetchone()
    return str(row["updated_at"]) if row is not None else ""


def _expired_history(reader: _Reader, definition: WatcherDefinition, cursor: Optional[str],
                     values: Mapping[str, Optional[str]], exc: WatcherBroken, started: datetime) -> _Rebaseline:
    """Whether the feed's "not found" (``exc``) refused only its old cursor: Gmail answers a
    ``startHistoryId`` past its kept history with the same 404 it gives for anything missing, so the
    reason alone does not tell. Confirmed by the provider itself: its current cursor (``start_cursor``)
    is newer than the stored one, the same feed read from that current cursor works, and the old cursor
    asked once more still answers "not found". Anything else, a temporary failure of any read included,
    raises (``exc`` when unconfirmed) so the tick keeps its cursor for the retry."""
    if cursor is None or definition.cursor_from is not CursorFrom.response or definition.start_cursor is None \
            or definition.bootstrap is None or not missing_item(exc):
        raise exc
    profile = reader.read(definition.start_cursor, values)
    current = str(path_get(profile, definition.start_cursor_path) or "")
    if not current or _as_number(current) <= _as_number(cursor):
        raise exc  # the provider's history is not past the cursor: not an expired cursor
    try:
        reader.read(definition.feed, {**values, "cursor": current})
    except WatchPaused:
        raise
    except WatcherBroken:
        raise exc from None  # the feed fails from any cursor: the account's 404, not the cursor's
    try:
        reader.read(definition.feed, values)  # the old cursor again: a passing 404 is no expiry
    except WatchPaused:
        raise
    except WatcherBroken as again:
        if not missing_item(again):
            raise
    else:
        raise exc  # it reads now: nothing restarts; the tick keeps its cursor and the next reads on
    logger.warning("Watcher %s: history cursor %s is older than the provider keeps; starting over from %s",
                   reader.account.key, cursor, current)
    # Only a few of the newest inbox mails are read again (the bootstrap), so the whole span from the
    # old cursor to this restart may have been missed in part.
    return _Rebaseline(start_response=profile, bootstrap=definition.bootstrap,
                       since=_cursor_saved_at(reader.account.key), until=started.isoformat(timespec="seconds"))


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


@dataclass(frozen=True)
class _DetailProgress:
    """The items a tick cut short by the detail budget already read in full and committed (queued, or
    filtered with no row) that its cursor could not move past: every message of one Gmail history
    record shares the record's stamp, so a record of more than ``_MAX_DETAILS`` unread messages keeps
    the cursor before it. Without these the next tick would read the same first ones again (filtered
    mail leaves no row to skip it by) and never reach the rest. Kept only for the cursor and watch they
    were read at, and saved only after the commit: a crash in between re-reads them, never skips one."""

    cursor: str
    generation: Optional[str]
    done: frozenset[str]
    # The message the tick was cut at because the deletion record ran out of pages before naming it,
    # and the stamp it was read through (``_DeletionProof``): the next tick reads the record on from there.
    deletion: Optional[tuple[str, str]] = None

    @staticmethod
    def _stored(account: str, cursor: Optional[str], generation: Optional[str]) -> Optional[dict]:
        stored = read_state(detail_progress_key(account)) if cursor is not None else None
        try:
            raw = json.loads(stored[0]) if stored is not None else None
        except ValueError:
            return None
        if not isinstance(raw, dict) or raw.get("cursor") != cursor or raw.get("generation") != generation \
                or not isinstance(raw.get("done"), list):
            return None
        return raw

    @classmethod
    def load(cls, account: str, cursor: Optional[str], generation: Optional[str]) -> frozenset[str]:
        raw = cls._stored(account, cursor, generation)
        return frozenset(str(item_id) for item_id in raw["done"]) if raw is not None else frozenset()

    @classmethod
    def deletion_at(cls, account: str, cursor: Optional[str], generation: Optional[str]) -> Optional[tuple[str, str]]:
        """Where an earlier tick at this cursor and watch left the deletion proof of the message it was
        cut at; None when it left none, or anything it saved is malformed (the proof starts at the cursor)."""
        raw = cls._stored(account, cursor, generation)
        deletion = raw.get("deletion") if raw is not None else None
        if not isinstance(deletion, dict):
            return None
        item, through = deletion.get("item"), deletion.get("through")
        if not isinstance(item, str) or not item or not isinstance(through, str) or not through.isdigit():
            return None
        return item, through

    @classmethod
    def after(cls, definition: WatcherDefinition, listed: list[Mapping[str, Any]], done_before: frozenset[str],
              pending: list[Mapping[str, Any]], handled: int, cursor: Optional[str],
              generation: Optional[str], deletion: Optional[tuple[str, str]] = None) -> _DetailProgress:
        """What the next tick at ``cursor`` need not read again after a tick cut short by the detail
        budget (``handled`` of the ``pending`` items): the ``listed`` items read in full by it or an
        earlier tick that a listing from ``cursor`` still lists; nothing for an uncut tick or no cursor.
        ``deletion``: the proof the tick was cut at (``_DeletionProof.left``), kept only for a cursor
        that still lists that message."""
        cut = handled < len(pending)
        read_through = {*done_before, *(item_key(definition, item) for item in pending[:handled])} if cut else set()
        done: set[str] = set()
        for item in listed if cursor else ():
            key = item_key(definition, item)
            if key is not None and key in read_through and not _behind(definition, item, str(cursor)):
                done.add(key)
        keep = cut and cursor and deletion is not None and handled < len(pending) \
            and item_key(definition, pending[handled]) == deletion[0] \
            and not _behind(definition, pending[handled], str(cursor))
        return cls(cursor=str(cursor or ""), generation=generation, done=frozenset(done),
                   deletion=deletion if keep else None)

    def writes(self, definition: WatcherDefinition, account: str) -> dict[str, Optional[str]]:
        """Saved when anything is left to skip or prove; otherwise the account keeps none (None deletes it)."""
        if definition.detail is None:
            return {}
        if not self.done and self.deletion is None:
            return {detail_progress_key(account): None}
        record: dict[str, Any] = {"cursor": self.cursor, "generation": self.generation, "done": sorted(self.done)}
        if self.deletion is not None:
            record["deletion"] = {"item": self.deletion[0], "through": self.deletion[1]}
        return {detail_progress_key(account): json.dumps(record)}


def _unread(definition: WatcherDefinition, account: str, cursor: Optional[str], generation: Optional[str],
            listed: list[Mapping[str, Any]]) -> tuple[frozenset[str], list[Mapping[str, Any]]]:
    """The ids an earlier tick at this cursor already read and committed, and the listed items left."""
    done = _DetailProgress.load(account, cursor, generation) if definition.detail else frozenset()
    return done, [item for item in listed if item_key(definition, item) not in done] if done else listed


def _behind(definition: WatcherDefinition, item: Mapping[str, Any], cursor: str) -> bool:
    """Whether an ascending feed listed from ``cursor`` lists ``item`` no more."""
    stamp = str(item.get("_stamp") or "")
    return bool(definition.item_stamp and not definition.newest_first and stamp
                and _as_number(stamp) <= _as_number(cursor))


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


def _instant_or_none(stamp: str) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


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

    def dumps(self) -> str:
        return json.dumps({"page": self.page, "values": self.values, "high": self.high, "low": self.low,
                           "stalled": self.stalled})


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


def _side_reader(reader: _Reader, definition: WatcherDefinition, account: str) -> SideRead:
    """How a side listing reads (``awareness.calendar_listings``): the feed's own paging and detail
    budget; a failed read is None (logged there), so it never blocks the window feed."""
    def read(call: Call, values: dict[str, Any], page: Optional[str]):
        try:
            listing = _fetch(reader, call, definition.items, definition, values, scoped=True, page=page)
            items, handled = _with_details(reader, definition, account, listing.items, values)
        except WatchPaused:
            raise  # the tick ends: no other listing is read either
        except WatcherBroken as exc:
            logger.info("Watcher %s: a side listing failed: %s", account, exc)
            return EXPIRED if cursor_expired(exc) else None
        if handled < len(listing.items):  # cut by the detail budget: this tick's pages again
            return items[:handled], False, page
        return items, listing.complete, listing.next_page
    return read


def run_watch_tick(account: WatchAccount, *, now: Optional[datetime] = None) -> TickResult:
    """Read the account's changes since its cursor, filter them, queue them, advance the cursor.

    Everything it keeps for the account (the side listings' first pin, read evidence, the rows,
    cursor and event starts, the backlog, the side listings' state, the tick event) is written only
    inside the watch it began in (:func:`current_watch`, its generation read before anything else):
    a stop landing meanwhile, or a stop and a new watch, gets none of it, so a stopped account keeps
    nothing and a new watch starts from a fresh baseline. A pause landing meanwhile also stops every
    further read (:class:`WatchPaused`, checked before each one) and keeps nothing of the tick."""
    try:
        return _run_watch_tick(account, now=now)
    except WatchPaused as exc:
        logger.info("Watcher %s: paused while it read; reading and keeping nothing more", account.key)
        return TickResult(app=exc.app, seen=0, queued=0, filtered=0, cursor=read_cursor(account.key))


@dataclass(frozen=True)
class _Restart:
    """The window feed's cursor (or its backlog's frozen query) was older than the provider keeps
    changes: this tick read from ``values`` (a recent cursor) instead; ``expired`` is where it was."""

    expired: str
    values: dict[str, Optional[str]]


def _main_listing(reader: _Reader, definition: WatcherDefinition, cursor: Optional[str],
                  values: dict[str, Optional[str]], query_values: dict[str, Optional[str]], first_page: Optional[str],
                  started: datetime) -> tuple[_Listing, Optional[_Restart]]:
    """The tick's main listing: the bootstrap of a new watch, else the feed from the cursor. A feed
    whose cursor is a time (Calendar's ``updatedMin``) refused as too old restarts from a recent bound
    (the same catch-up a new watch counts as new): every retry with it would be refused the same way.
    Any other failure, a temporary one included, is raised so the tick keeps its cursor for the retry."""
    if cursor is None and definition.bootstrap is not None:
        return _fetch(reader, definition.bootstrap, definition.bootstrap_items, definition, values, scoped=False), None
    try:
        return _fetch(reader, definition.feed, definition.items, definition, query_values, scoped=True,
                      page=first_page), None
    except WatcherBroken as exc:
        bound, asked = started - CATCH_UP, str(query_values.get("cursor") or cursor)
        if cursor is None or definition.cursor_from is not CursorFrom.tick_start or not cursor_expired(exc) \
                or (asked_at := _instant_or_none(asked)) is None or asked_at >= bound:
            raise  # a temporary failure, or no newer bound to restart from: retried next tick
    fresh = {**values, "cursor": bound.isoformat(timespec="seconds"), "now": started.isoformat(timespec="seconds"),
             "query": definition.search_query or None,
             "horizon": (started + timedelta(days=definition.window_days)).isoformat(timespec="seconds")}
    logger.warning("Watcher %s: cursor %s is older than the provider keeps changes; reading from %s",
                   reader.account.key, asked, fresh["cursor"])
    listing = _fetch(reader, definition.feed, definition.items, definition, fresh, scoped=True)
    return listing, _Restart(expired=asked, values=fresh)


def _tick_state(account: str, definition: WatcherDefinition, resume: Optional[_Backlog], stale_backlog: bool,
                progress: _DetailProgress, side: SideListings) -> dict[str, Optional[str]]:
    """What the tick saves beside its rows and cursor, in their transaction (``queue.commit_tick``):
    the backlog it continues (or none: one it finished, or a restarted feed's expired one, deleted),
    the detail progress and the side listings' state. A backlog this tick started after a restart is
    the new one and is kept."""
    state: dict[str, Optional[str]] = {}
    if resume is not None:
        state[resume_key(account)] = resume.dumps()
    elif stale_backlog:
        state[resume_key(account)] = None
    return {**state, **progress.writes(definition, account), **side.writes(account)}


def _tick_gaps(app: str, restart: Optional[_Restart], side: SideListings,
               rebaseline: Optional[_Rebaseline]) -> list[tuple[str, str, str]]:
    """Every span a listing could no longer read, recorded for the user with the commit
    (``queue.note_coverage_gap``, told by ``awareness.notices``)."""
    spans = [(restart.expired, str(restart.values["cursor"]))] if restart else []
    if rebaseline is not None:
        spans.append((rebaseline.since, rebaseline.until))
    return [(app, since, until) for since, until in [*spans, *side.gaps()] if since and until]


def _first_listing(reader: _Reader, definition: WatcherDefinition, cursor: Optional[str],
                   values: dict[str, Optional[str]], query_values: dict[str, Optional[str]],
                   first_page: Optional[str], started: datetime
                   ) -> tuple[_Listing, Optional[_Restart], Optional[_Rebaseline]]:
    """:func:`_main_listing`, or, when the provider confirms the feed's history cursor expired
    (:func:`_expired_history`), the bootstrap listing a new watch starts from."""
    try:
        return (*_main_listing(reader, definition, cursor, values, query_values, first_page, started), None)
    except WatchPaused:
        raise
    except WatcherBroken as exc:
        rebaseline = _expired_history(reader, definition, cursor, values, exc, started)
    fresh = {**values, "cursor": None}
    listing = _fetch(reader, rebaseline.bootstrap, definition.bootstrap_items, definition, fresh, scoped=False)
    return listing, None, rebaseline


def _run_watch_tick(account: WatchAccount, *, now: Optional[datetime] = None) -> TickResult:
    generation = watch_generation(account.key)
    definition = definition_for(account)
    reader = _Reader(account=account, app=definition.app, generation=generation)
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
    stale_backlog = backlog is not None
    listing, restart, rebaseline = _first_listing(reader, definition, cursor, values, query_values, first_page, started)
    if restart is not None:  # its cursor had expired: read from a recent bound, its backlog discarded
        cursor, values, query_values, backlog = restart.values["cursor"], restart.values, restart.values, None
    if rebaseline is not None:  # its history had expired: a new watch's baseline from the provider's cursor
        cursor, backlog, start_response = None, None, rebaseline.start_response
        values = {**values, "cursor": None}
    # Items an earlier tick at this cursor already read and committed are not read (or judged) again.
    done, pending = _unread(definition, account.key, cursor, generation, listing.items)
    proof = _DeletionProof(resume=_DetailProgress.deletion_at(account.key, cursor, generation)
                           if definition.deleted_feed is not None else None)
    items, handled = _with_details(reader, definition, account.key, pending, values, proof)
    side = read_side_listings(definition, _side_reader(reader, definition, account.key), account.key, cursor,
                              started, values, lambda: current_watch(account.key, generation))
    window_keys = {key for key in (item_key(definition, item) for item in items) if key}
    beyond = dataclasses.replace(side.moved_out, items=[
        item for item in side.moved_out.items if item_key(definition, item) not in window_keys])
    complete = listing.complete and handled == len(pending)
    rule = FILTERS[definition.app]
    ctx = TickContext(now=started, window_days=definition.window_days, cursor=cursor,
                      horizon=frozen_horizon(values) if definition.window_days else None)
    # The first tick of a new watch is a baseline: its cursor is the watermark at the newest existing
    # item, and of what already exists only the last CATCH_UP is new; older mail never wakes anyone.
    # The cutoff rides in the saved backlog, so a first scan longer than one tick keeps it to the end.
    if cursor is None and backlog is None:
        values["catch_up"] = (started - CATCH_UP).isoformat()
    catch_up_since = datetime.fromisoformat(str(values["catch_up"])) if cursor is None and values.get("catch_up") else None
    changes: dict[str, Change] = {}
    # item id -> window end: queued only if it moved out of the window / a startless cancellation was
    # upcoming inside it ("" for neither), judged where the rows commit
    moved_out: dict[str, str] = {}
    cancelled_within: dict[str, str] = {}
    automated = 0
    for item in items:
        item_id = item_key(definition, item)
        if catch_up_since is not None and not caught_up(item, definition.item_time, catch_up_since):
            continue
        kind = rule(item, ctx) if item_id else None
        automated += bool(item_id and not kind and definition.app == "gmail" and automated_mail(item))
        if item_id and not kind and definition.app == "googlecalendar" and (late := calendar_at_commit(item, ctx)):
            kind, moved_out[item_id], cancelled_within[item_id] = late
        if item_id and kind:
            changes[item_id] = Change(app=definition.app, item_id=item_id, kind=kind, summary=summarize(definition, item))
    noted = [*items, *moved_out_changes(
        definition, beyond, cursor, lambda item: item_key(definition, item),
        lambda item, kind: Change(app=definition.app, item_id=str(item_key(definition, item)), kind=kind,
                                  summary=summarize(definition, item)), changes, moved_out)]
    listed = {key for key in (item_key(definition, item) for item in noted) if key}
    # Every listed event is noted, queued or not (filtered, the first baseline's older ones), so a later
    # move can say where it was; commit_tick judges stale revisions and moves in its transaction. The
    # slice the window rolled over comes last and only seeds events never seen (no row; a change of one
    # is judged when the window feed reads it, never taken over by the slice's look at it).
    revisions: list[EventRevision] = []
    if definition.app == "googlecalendar":
        for item in noted:
            item_id = item_key(definition, item)
            if (revision := event_revision(item, item_id if item_id in changes else None,
                                           moved_out.get(item_id or "", ""),
                                           cancelled_within.get(item_id or "", ""))) is not None:
                revisions.append(revision)
        revisions += [dataclasses.replace(revision, seed_only=True) for item in side.window_slice.items
                      if item_key(definition, item) not in listed
                      and (revision := event_revision(item, None)) is not None]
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
    elif listing.next_page and handled == len(pending) and _resumable(definition):
        low = _lowest([backlog.low if backlog else None, *(str(i.get("_stamp") or "") for i in listing.items)])
        # No older message this tick: the anchor day alone filled the budget; continue it by page.
        stalled = bool(backlog and backlog.low and low == backlog.low)
        page = _resume_page(definition, listing.next_page)
        new_cursor, resume = cursor, _Backlog(page=page, values=dict(values), high=high, low=low, stalled=stalled)
    else:
        new_cursor = _partial_cursor(definition, pending, handled, cursor)
    # Cut by the detail budget: what was read in full is remembered with the cursor it stays behind
    # (a first tick's cursor comes from its start call, past everything listed: nothing to remember).
    progress = _DetailProgress.after(definition, listing.items, done, pending, handled,
                                     None if start_response is not None else new_cursor, generation, proof.left)
    check_run()
    dropped: set[str] = set()
    seen = len(items) + len(beyond.items)
    with current_watch(account.key, generation) as current:
        if not current:
            logger.info("Watcher %s: stopped or paused while it read; keeping nothing of this tick", account.key)
            return TickResult(app=definition.app, seen=seen, queued=0, filtered=0, cursor=cursor)
        if definition.app == "gmail":
            sent_from_watcher(items, started)  # the user's own mail is never queued, but says who matters
        # The backlog, detail progress, side listings' state and every gap are saved with the items and
        # cursor in one transaction: a crash before it re-reads them (and meets an expiry again), never
        # skips them or keeps a restarted cursor without telling its gap.
        queued = commit_tick(account.key, list(changes.values()), new_cursor, event_revisions=revisions,
                             dropped=dropped,
                             state=_tick_state(account.key, definition, resume, stale_backlog, progress, side),
                             gaps=_tick_gaps(definition.app, restart, side, rebaseline))
        # Filtered: everything the window and moved-out listings read that is no change, or a change the
        # commit judged stale or never upcoming (the slice's notes are not changes and are not counted).
        filtered = seen - (len(changes) - len(dropped))
        record_event("tick", account=account.key, items=seen, filtered=filtered)
        if automated:  # clear machine mail sorted without a model call: counts among the items sorted
            record_event(EVENT_SORTED_IN_CODE, account=account.key, items=automated)
    prune(tick_start)
    logger.info("Watcher %s: %d seen, %d new, %d filtered, cursor %s%s", account.key, seen, queued,
                filtered, new_cursor, f", resumes at page {resume.page}" if resume else "")
    return TickResult(app=definition.app, seen=seen, queued=queued, filtered=filtered, cursor=new_cursor)
