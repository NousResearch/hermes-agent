"""The Calendar watcher's two bounded side listings, beside its window feed (``awareness.pull``).

The window feed asks for events changed since the cursor that start before the window's end
(``timeMax``), so on its own it never sees:

- a meeting moved past the window (``moved_out_feed``: changed since its own cursor, ending past the
  window, series unexpanded). Its items are judged against that listing's own frozen window: one moved
  out of the window is a candidate, queued only if where Hermes last saw it was upcoming
  (``queue.commit_tick``); one starting inside it is an ordinary change; a series' own item is only
  ever a candidate (its occurrences are what the window feed reports).
- an event nobody edits that the rolling window reaches (``window_slice_feed``: starting in the slice
  the window's end moved over since the last read). Those are only noted, never queued or told, so a
  later move of one says where it was.

Each listing keeps its own state (``queue.moved_out_key`` / ``queue.window_slice_key``): a cursor and,
while unfinished, its page token with its query frozen (cursor, start, a whole-second horizon).
Later ticks continue the frozen query page by page and only a listing read to its end moves its
cursor, so no number of equal stamps and no response order can make it skip or stall. A failed
read never blocks the window feed: a fresh listing is asked again next tick; a resumed one restarts
its frozen query from the first page (a page token can expire), already-queued rows deduplicated.
The first tick of a watch reads the window alone; the slice starts where that window ended.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any, Callable, ContextManager, Mapping, Optional

from awareness.filters import FILTERS, TickContext, calendar_moved_out
from awareness.queue import Change, moved_out_key, read_state, window_slice_key, write_state
from awareness.watchers import Call, WatcherDefinition

__all__ = ["EXPIRED", "SideListing", "SideListings", "SideRead", "frozen_horizon", "is_series", "moved_out_changes",
           "read_side_listings"]

logger = logging.getLogger(__name__)

Item = Mapping[str, Any]
# A side read's answer when the provider refused its cursor as older than the changes it keeps
# (``awareness.pull.cursor_expired``): no retry with that cursor can work.
EXPIRED: Any = object()
# Read one listing from ``page`` (None: the first) with ``values``: (items read in full, complete, the
# page to continue from), None when the read failed (retried next tick), or :data:`EXPIRED`.
SideRead = Callable[[Call, dict[str, Any], Optional[str]], Any]
# Entered around a write made before the tick commits: True while the watch the tick began in is
# still current (``awareness.pull.current_watch``); False writes nothing.
Current = Callable[[], ContextManager[bool]]


def _when(stamp: Any) -> Optional[datetime]:
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def frozen_horizon(values: Mapping[str, Any]) -> Optional[datetime]:
    """The window's end a query asked for (``{horizon}``, a whole second), to judge its items by."""
    return _when(values.get("horizon"))


def is_series(item: Item) -> bool:
    """A recurring series' own item (unexpanded listing): it carries a recurrence and is no occurrence."""
    return bool(item.get("recurrence")) and not item.get("recurringEventId")


@dataclass(frozen=True)
class SideListing:
    """One side listing's items this tick, its query values, and its state to save after the commit
    (None: leave the saved state as it was)."""

    items: list[Item]
    values: Optional[dict[str, Any]] = None
    state: Optional[dict[str, Any]] = None

    current_horizon: Optional[datetime] = None
    # (expired cursor, the recent bound it restarted from) when its cursor was too old to read from:
    # changes in between may have been missed (``queue.note_coverage_gap``); (None, None) otherwise.
    gap: tuple[Optional[str], Optional[str]] = (None, None)

    def context(self, definition: WatcherDefinition, cursor: Optional[str]) -> Optional[TickContext]:
        if self.values is None or (now := _when(self.values.get("now"))) is None:
            return None
        return TickContext(now=now, window_days=definition.window_days, cursor=cursor,
                           horizon=frozen_horizon(self.values))


def _load(key: str) -> dict[str, Any]:
    stored = read_state(key)
    try:
        raw = json.loads(stored[0]) if stored else {}
    except (TypeError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _side(read: SideRead, call: Call, key: str, fresh: Callable[[Optional[str]], Optional[dict[str, Any]]],
          done: str, current: Current) -> SideListing:
    """Read one side listing: its frozen query from the saved page, or a fresh query from its cursor
    (``fresh`` builds it; None: nothing to read). Read to the end, its cursor becomes ``values[done]``."""
    saved = _load(key)
    cursor = saved.get("cursor") if isinstance(saved.get("cursor"), str) else None
    frozen = saved.get("values")
    if isinstance(frozen, dict):
        values, page = dict(frozen), (saved.get("page") or None)
    else:
        values, page = fresh(cursor), None
        if values is None:
            return SideListing([])
    # Pin the first lower bound before the main feed can advance independently.
    # A failed read or a crash before SideListings.save must retry from here.
    if cursor is None and values.get("cursor"):
        cursor = values["cursor"]
        with current() as still:
            if not still:  # stopped since the tick began: it pins nothing and reads no more
                return SideListing([])
            write_state(key, json.dumps({"cursor": cursor}))
    result = read(call, values, page)
    gap: tuple[Optional[str], Optional[str]] = (None, None)
    if result is EXPIRED:
        # Its cursor (or frozen query) is older than the provider keeps changes: discard both and read
        # again from the fresh lower bound (the window feed's cursor, already recent). The saved state
        # keeps the expired cursor until the tick commits the new one together with its gap
        # (``queue.commit_tick``): a stop or crash before then meets the expiry again and still tells it.
        expired, values, page = values.get("cursor"), fresh(None), None
        if values is None or not values.get("cursor") or values.get("cursor") == expired:
            logger.info("Calendar side listing %s: cursor expired with no newer bound; retried next tick", key)
            return SideListing([])
        cursor = values["cursor"]
        gap = (str(expired or ""), str(cursor))
        with current() as still:
            if not still:  # stopped since the tick began: it reads no more
                return SideListing([])
        logger.warning("Calendar side listing %s: cursor %s expired; restarted from %s", key, expired, cursor)
        result = read(call, values, page)
        if result is None or result is EXPIRED:
            return SideListing([], state={"cursor": cursor}, gap=gap)
    if result is None:
        logger.info("Calendar side listing %s failed; retried next tick", key)
        return SideListing([], state={"cursor": cursor, "values": values} if isinstance(frozen, dict) else None)
    items, complete, next_page = result
    if complete:
        return SideListing(items, values, {"cursor": values[done]}, gap=gap)
    return SideListing(items, values, {"cursor": cursor, "values": values, "page": next_page}, gap=gap)


@dataclass(frozen=True)
class SideListings:
    moved_out: SideListing
    window_slice: SideListing
    first_horizon: Optional[str] = None  # the first tick's window end: where the slice starts

    def writes(self, account: str) -> dict[str, str]:
        """The listings' state to save, committed with the tick (``queue.commit_tick(state=...)``)."""
        out: dict[str, str] = {}
        if self.moved_out.state is not None:
            out[moved_out_key(account)] = json.dumps(self.moved_out.state)
        if self.window_slice.state is not None:
            out[window_slice_key(account)] = json.dumps(self.window_slice.state)
        elif self.first_horizon and read_state(window_slice_key(account)) is None:
            out[window_slice_key(account)] = json.dumps({"cursor": self.first_horizon})
        return out

    def gaps(self) -> list[tuple[str, str]]:
        """The spans a listing whose cursor expired could no longer read (``queue.note_coverage_gap``)."""
        return [(since, until) for since, until in (self.moved_out.gap, self.window_slice.gap) if since and until]


def read_side_listings(definition: WatcherDefinition, read: SideRead, account: str, cursor: Optional[str],
                       started: datetime, window_values: Mapping[str, Any], current: Current) -> SideListings:
    """This tick's side listings (none before the account's first cursor: its first tick's window
    listing is the baseline, and the slice starts at that window's end)."""
    if cursor is None:
        return SideListings(SideListing([]), SideListing([]), first_horizon=str(window_values.get("horizon") or ""))
    now = started.isoformat(timespec="seconds")
    horizon = (started.replace(microsecond=0) + timedelta(days=definition.window_days)).isoformat()
    moved_out = SideListing([])
    if definition.moved_out_feed is not None:
        moved_out = _side(read, definition.moved_out_feed, moved_out_key(account),
                          lambda since: {"cursor": since or cursor, "now": now, "horizon": horizon}, "now", current)
        moved_out = replace(moved_out, current_horizon=datetime.fromisoformat(horizon))
    window_slice = SideListing([])
    if definition.window_slice_feed is not None:
        def fresh_slice(since: Optional[str]) -> Optional[dict[str, Any]]:
            # A watch from before the slice existed reads its whole window once (``now``), then slices.
            start, end = _when(since or now), _when(horizon)
            return None if start is None or end is None or start >= end else \
                {"from": start.isoformat(), "now": now, "horizon": horizon}

        window_slice = _side(read, definition.window_slice_feed, window_slice_key(account), fresh_slice, "horizon", current)
    return SideListings(moved_out, window_slice)


def moved_out_changes(definition: WatcherDefinition, listing: SideListing, cursor: Optional[str],
                      key: Callable[[Item], Optional[str]], change: Callable[[Item, str], Change],
                      changes: dict[str, Change], moved_out: dict[str, str]) -> list[Item]:
    """Sort the moved-out listing's items into ``changes`` (and ``moved_out`` for the candidates),
    judged by that listing's own frozen window; returns the items to note. A series' own item is a
    candidate or nothing (never noted: its occurrences are what is saved)."""
    ctx = listing.context(definition, cursor)
    if ctx is None:
        return []
    rule = FILTERS[definition.app]
    noted: list[Item] = []
    for item in listing.items:
        item_id = key(item)
        if not item_id or item_id in changes:
            continue
        if out := calendar_moved_out(item, ctx):
            # A resumed page can contain a live edit to a meeting that entered
            # the window since the query began. Keep the request frozen, but
            # judge its prior start against the later window for such edits.
            updated = _when(item.get("updated"))
            current = listing.current_horizon
            if updated and updated >= ctx.now and current and current > datetime.fromisoformat(out):
                out = current.isoformat()
            changes[item_id], moved_out[item_id] = change(item, "event"), out
        elif is_series(item):
            continue
        elif kind := rule(item, ctx):  # starts inside this listing's window: an ordinary change
            changes[item_id] = change(item, kind)
        noted.append(item)
    return noted
