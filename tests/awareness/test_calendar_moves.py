"""A moved event says where it was: the start Hermes last saw for it on this account, from the feed or
a push, never a guess. The starts are saved in the same transaction as the queued rows and the
cursor, so a run stopped before it commits leaves nothing half-done and its retry still says where
the event was. An older revision never overwrites a newer one; an event never seen at another start
(or forgotten) carries no ``moved_from``."""

from __future__ import annotations

import dataclasses
import json
import sys
from datetime import UTC, datetime, timedelta

import pytest

from awareness import pull, push, queue
from awareness.consent import WatchAccount, set_watching
from awareness.queue import EVENT_STARTS_KEEP, delete_state, event_starts_key, list_changes, read_state
from awareness.watch_jobs import ensure_watcher_job, start_watching, stop_watching
from hermes_time import now as hermes_now
from tests.awareness import test_push_events

portal = test_push_events.portal

KEY = "googlecalendar@conn_2"
RUN = frozenset({KEY})


class Cal:
    """The watched calendar: events by id, each edit a new ``updated`` revision on the calendar's own
    clock, which the ticks share. ``events.list`` honours its request the way Google does: ``updatedMin``
    (last modified at or after), ``timeMin`` (ends after), ``timeMax`` (starts before), ``showDeleted``,
    ``singleEvents`` (a series as its occurrences, else as its own item plus its moved occurrences),
    ``maxResults`` pages behind an opaque token; ``orderBy`` is ignored (no order is promised)."""

    def __init__(self) -> None:
        now = hermes_now().replace(microsecond=0)
        # Edits before the first tick are older than its catch-up: the seed queues none of them.
        self.clock = now - timedelta(hours=3)
        self.base = (now + timedelta(hours=3)).replace(minute=0, second=0)
        self.events: dict[str, dict] = {}
        self.series: dict[str, dict] = {}  # series id -> its own item; occurrences are in ``events``
        self.lists: list[dict] = []
        self.page_size = 0  # a page the server cuts shorter than maxResults
        self.fail: set[str] = set()  # "window" / "moved_out" / "slice": that listing answers an error
        self.stamp_frozen = ""  # every edit stamped with this one instant (a bulk import)

    def at(self, hours: float) -> str:
        return (self.base + timedelta(hours=hours)).isoformat()

    def stamp(self) -> str:
        self.clock += timedelta(seconds=1)
        return self.stamp_frozen or self.clock.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    def tick_now(self, micros: int = 0):
        self.clock = max(self.clock + timedelta(seconds=1), hermes_now().replace(microsecond=0))
        return self.clock.replace(microsecond=micros)

    def set(self, event_id: str, hours: float, status: str = "confirmed", **extra) -> dict:
        self.events[event_id] = {"id": event_id, "status": status, "summary": "1:1", "updated": self.stamp(),
                                 "start": {"dateTime": self.at(hours)},
                                 "end": {"dateTime": self.at(hours + 0.5)}, **extra}
        return dict(self.events[event_id])

    def set_series(self, series_id: str, first: float, count: int = 3, every: float = 7 * 24,
                   tombstones: str = "") -> dict:
        """A weekly series: its own item (first start, a recurrence) and its occurrences, each keyed by
        its original slot like the provider's instance ids. Set again (the whole series moved), its old
        occurrences are gone; with ``tombstones`` ("start" / "no start") each is listed as cancelled
        (with or without its start), as a provider may report them."""
        updated = self.stamp()
        for key in [k for k, e in self.events.items() if e.get("recurringEventId") == series_id]:
            old = self.events.pop(key)
            if tombstones and old["status"] != "cancelled":
                tomb = {**old, "status": "cancelled", "updated": updated, "_bound_start": old["start"]["dateTime"],
                        "_bound_end": old["end"]["dateTime"]}
                if tombstones == "no start":
                    tomb = {k: v for k, v in tomb.items() if k not in ("start", "end", "originalStartTime")}
                self.events[key + "~"] = tomb
        self.series[series_id] = {"id": series_id, "status": "confirmed", "summary": "Weekly", "updated": updated,
                                  "recurrence": ["RRULE:FREQ=WEEKLY"], "start": {"dateTime": self.at(first)},
                                  "end": {"dateTime": self.at(first + 0.5)},
                                  "_last_end": self.at(first + every * (count - 1) + 0.5)}
        for n in range(count):
            at = first + every * n
            self.events[f"{series_id}_{int(at)}"] = {
                "id": f"{series_id}_{int(at)}", "status": "confirmed", "summary": "Weekly", "updated": updated,
                "recurringEventId": series_id, "originalStartTime": {"dateTime": self.at(at)},
                "start": {"dateTime": self.at(at)}, "end": {"dateTime": self.at(at + 0.5)}}
        return dict(self.series[series_id])

    def touch_series(self, series_id: str) -> dict:
        """An edit of the series' own item that moves nothing (a new title)."""
        self.series[series_id] = {**self.series[series_id], "updated": self.stamp(), "summary": "Renamed"}
        return dict(self.series[series_id])

    def _listed(self, args: dict) -> list[dict]:
        def when(value: str) -> datetime:
            return datetime.fromisoformat(value)

        if args.get("singleEvents") is False:
            pool = [*self.series.values(), *(e for e in self.events.values()
                                            if e.get("recurringEventId") and e.get("_moved"))]
            pool += [e for e in self.events.values() if not e.get("recurringEventId")]
        else:
            pool = list(self.events.values())
        found = []
        for event in pool:
            end = event.get("_last_end") or event.get("_bound_end") or event["end"]["dateTime"]
            start = event.get("_bound_start") or event["start"]["dateTime"]
            if args.get("updatedMin") and when(event["updated"]) < when(args["updatedMin"]):
                continue
            if args.get("timeMin") and when(end) <= when(args["timeMin"]):
                continue
            if args.get("timeMax") and when(start) >= when(args["timeMax"]):
                continue
            if event["status"] == "cancelled" and not args.get("showDeleted"):
                continue
            found.append({**{k: v for k, v in event.items() if not k.startswith("_")}, "id": event["id"].rstrip("~")})
        return sorted(found, key=lambda e: e["id"], reverse=True)  # no promised order

    def read(self, request, *, connect_mcp: bool = False) -> dict:
        from tools.connectors.read_request import ConnectorReadError, Failure

        if request.tool == "GOOGLECALENDAR_EVENTS_LIST":
            args = dict(request.arguments)
            self.lists.append(args)
            name = "moved_out" if args.get("singleEvents") is False else \
                "window" if args.get("showDeleted") else "slice"
            if name in self.fail:
                raise ConnectorReadError(Failure.failed, f"the {name} listing answered 503")
            found, size = self._listed(args), int(args.get("maxResults") or 250)
            size = min(size, self.page_size) if self.page_size else size
            offset = int(str(args.get("pageToken") or "tok0")[3:])
            page = {"items": found[offset:offset + size]}
            if offset + size < len(found):
                page["nextPageToken"] = f"tok{offset + size}"
            return {"response": {"data": page}}
        event_id = request.arguments["event_id"]
        return {"response": {"data": self.series.get(event_id) or self.events[event_id]}}


@pytest.fixture
def cal(portal, monkeypatch):
    c = Cal()
    monkeypatch.setattr(pull, "connector_read", c.read)
    monkeypatch.setattr(sys.modules[__name__], "_CAL", [c])
    set_watching(WatchAccount.parse("googlecalendar/cal@conn_2"), True)
    ensure_watcher_job(WatchAccount.parse("googlecalendar/cal@conn_2"))
    return c


_CAL: list = []


def _tick(micros: int = 0):
    return pull.run_watch_tick(WatchAccount.parse("googlecalendar/cal@conn_2"), now=_CAL[-1].tick_now(micros))


def _push(portal, *payloads):
    portal.fake.events.clear()
    for data in payloads:
        portal.fake.add("googlecalendar", "conn_2", data)
    return push._commit([dict(e) for e in portal.fake.events], RUN)


def _moved(account: str = KEY) -> dict[str, str]:
    return {c.item_id: c.summary.get("moved_from", "") for c in list_changes(None, limit=5000) if c.account == account}


def _stored(account: str = KEY) -> dict:
    row = read_state(event_starts_key(account))
    return json.loads(row[0]) if row else {}


def test_a_pull_stopped_before_it_commits_keeps_nothing_and_its_retry_says_where_it_was(cal, monkeypatch):
    cal.set("e1", 0)
    _tick()
    before = _stored()
    revision = cal.set("e1", 1)
    real = pull.commit_tick

    def stopped(*args, **kwargs):
        raise RuntimeError("run stopped")

    monkeypatch.setattr(pull, "commit_tick", stopped)
    with pytest.raises(RuntimeError):
        _tick()
    assert _stored() == before  # nothing noted by the stopped run
    monkeypatch.setattr(pull, "commit_tick", real)
    _tick()
    assert _moved()[f"e1:{revision['updated']}"] == cal.at(0)


@pytest.mark.parametrize("watched_again", [False, True], ids=["stopped", "watched-again"])
@pytest.mark.parametrize("stop_during", ["window", "slice"])
def test_a_tick_stopped_while_it_reads_keeps_nothing_for_the_account(cal, monkeypatch, stop_during, watched_again):
    """A stop landing while a tick reads (before the side listing's first pin, or after it) ends that
    watch: the late tick writes back none of its state, so a stopped account keeps nothing and a new
    watch starts from a fresh baseline, never from the stopped watch's reads."""
    account = WatchAccount.parse("googlecalendar/cal@conn_2")
    cal.set("e1", 0)
    _tick()
    cal.set("e1", 1)
    real = cal.read

    def read(request, **kwargs):
        response = real(request, **kwargs)
        listed = request.arguments.get("singleEvents") is not False and not request.arguments.get("showDeleted")
        if request.tool == "GOOGLECALENDAR_EVENTS_LIST" and (stop_during == "slice") == listed:
            monkeypatch.setattr(pull, "connector_read", real)  # once
            stop_watching(account)
            if watched_again:
                start_watching(account)
        return response

    monkeypatch.setattr(pull, "connector_read", read)
    _tick()
    with queue.transaction() as conn:
        kept = sorted(row[0] for row in conn.execute("SELECT key FROM awareness_state WHERE key LIKE ?", (f"%{KEY}%",))
                      if not row[0].startswith("portal_watch:"))  # the new watch's own Portal mirror
        cursors = conn.execute("SELECT COUNT(*) FROM awareness_cursors WHERE account=?", (KEY,)).fetchone()[0]
    assert kept == [f"evidence_since:{KEY}"] and cursors == 0
    assert [c for c in list_changes(None, limit=5000) if c.account == KEY and c.state.value == "new"] == []
    assert "checked_at" not in queue.latest_evidence().get(KEY, {})


def test_a_push_that_fails_to_commit_leaves_the_move_for_the_pull(cal, portal, monkeypatch):
    cal.set("e1", 0)
    _tick()
    before = _stored()
    revision = cal.set("e1", 1)
    real = push.commit_tick

    def failed(*args, **kwargs):
        raise RuntimeError("database busy")

    monkeypatch.setattr(push, "commit_tick", failed)
    with pytest.raises(RuntimeError):
        _push(portal, {"event_id": "e1", "updated_at": revision["updated"]})
    assert _stored() == before
    monkeypatch.setattr(push, "commit_tick", real)
    _tick()
    assert _moved()[f"e1:{revision['updated']}"] == cal.at(0)


def test_a_distant_event_is_noted_though_filtered(cal):
    _tick()  # the first tick reads only the window
    cal.set("far", 20 * 24)  # outside the 14-day window: filtered, never queued
    _tick()
    assert _moved() == {}
    revision = cal.set("far", 2)  # moved into the window
    _tick()
    assert _moved() == {f"far:{revision['updated']}": cal.at(20 * 24)}


def test_a_pushed_then_pulled_move_is_one_row_and_two_moves_chain(cal, portal):
    cal.set("e1", 0)
    _tick()
    first = cal.set("e1", 1)
    assert _push(portal, {"event_id": "e1", "updated_at": first["updated"]}) == 1
    _tick()  # the pull lists the same revision: no second row
    assert _push(portal, {"event_id": "e1", "updated_at": first["updated"]}) == 0
    second = cal.set("e1", 2)
    _tick()
    assert {k: v for k, v in _moved().items() if v} == {f"e1:{first['updated']}": cal.at(0),
                                                        f"e1:{second['updated']}": cal.at(1)}


def test_two_moves_in_one_push_batch_each_say_where_they_were(cal, portal):
    cal.set("e1", 0)
    _tick()
    first, second = cal.set("e1", 1), cal.set("e1", 2)
    assert _push(portal, first, second) == 2  # full event payloads, in order
    assert {k: v for k, v in _moved().items() if v} == {f"e1:{first['updated']}": cal.at(0), f"e1:{second['updated']}": cal.at(1)}


def test_an_older_revision_arriving_late_never_becomes_the_last_seen_start(cal, portal):
    cal.set("e1", 0)
    _tick()
    older, newer = cal.set("e1", 1), cal.set("e1", 2)
    _push(portal, newer)
    _push(portal, older)  # reordered delivery of the earlier edit
    assert _moved()[f"e1:{newer['updated']}"] == cal.at(0)
    assert _moved().get(f"e1:{older['updated']}", "") == ""  # no guess from a stale revision
    assert _stored()["e1"][0] == cal.at(2)
    third = cal.set("e1", 3)
    _tick()
    assert _moved()[f"e1:{third['updated']}"] == cal.at(2)


def test_a_cancelled_event_and_another_account_carry_no_move(cal, portal):
    cal.set("e1", 0)
    _tick()
    cancelled = cal.set("e1", 0, status="cancelled")
    _tick()
    assert _moved()[f"e1:{cancelled['updated']}"] == ""
    assert _stored()["e1"][1:3] == [cancelled["updated"], True]  # kept as cancelled, at that revision
    assert _stored("googlecalendar@conn_9") == {}


def _rows(event_id: str) -> dict[str, str]:
    """The queued revisions of one event: item id -> kind."""
    return {c.item_id: c.kind for c in list_changes(None, limit=5000)
            if c.account == KEY and c.item_id.startswith(f"{event_id}:")}


def test_an_older_revision_pushed_after_a_newer_one_is_not_queued(cal, portal):
    cal.set("e1", 0)
    _tick()
    older, newer = cal.set("e1", 1), cal.set("e1", 2)
    assert _push(portal, newer) == 1
    assert _push(portal, older) == 0  # stale: the calendar already moved past it
    assert f"e1:{older['updated']}" not in _rows("e1") and f"e1:{newer['updated']}" in _rows("e1")
    assert _stored()["e1"][0] == cal.at(2)  # newer state untouched


def test_an_older_revision_later_in_the_same_batch_is_not_queued(cal, portal):
    cal.set("e1", 0)
    _tick()
    older, newer = cal.set("e1", 1), cal.set("e1", 2)
    assert _push(portal, newer, older) == 1
    assert f"e1:{older['updated']}" not in _rows("e1")


def test_the_same_revision_from_push_and_pull_is_still_one_row(cal, portal):
    cal.set("e1", 0)
    _tick()
    moved = cal.set("e1", 1)
    assert _push(portal, moved) == 1
    _tick()
    assert _push(portal, moved) == 0
    assert list(_rows("e1")).count(f"e1:{moved['updated']}") == 1


def test_a_true_cancellation_is_queued_and_a_late_pre_cancel_revision_is_not(cal, portal):
    cal.set("e1", 0)
    _tick()
    moved = cal.set("e1", 1)
    cancelled = cal.set("e1", 1, status="cancelled")
    assert _push(portal, cancelled) == 1
    assert _rows("e1")[f"e1:{cancelled['updated']}"] == "event_cancelled"
    assert _push(portal, moved) == 0  # the edit before the cancellation, delivered late
    assert f"e1:{moved['updated']}" not in _rows("e1")
    restored = cal.set("e1", 2)  # brought back later: a newer revision, queued, no move claimed
    _tick()
    assert _rows("e1")[f"e1:{restored['updated']}"] == "event"
    assert _moved()[f"e1:{restored['updated']}"] == ""


def test_at_most_the_kept_number_of_upcoming_events_and_a_forgotten_one_is_never_guessed(cal, monkeypatch):
    monkeypatch.setattr(queue, "EVENT_STARTS_KEEP", 20)
    for i in range(21):
        cal.events[f"e{i}"] = {"id": f"e{i}", "status": "confirmed", "updated": cal.stamp(),
                               "start": {"dateTime": cal.at(i / 10)}, "end": {"dateTime": cal.at(i / 10 + 1)}}
    _tick()
    stored = _stored()
    assert len(stored) == 20 and "e20" not in stored and "e0" in stored
    moved_last, moved_first = cal.set("e20", 5), cal.set("e0", 6)
    _tick()
    assert _moved()[f"e20:{moved_last['updated']}"] == ""
    assert _moved()[f"e0:{moved_first['updated']}"] == cal.at(0)


def test_the_real_cap_holds_two_thousand_upcoming_events(cal):
    assert EVENT_STARTS_KEEP == 2000
    revisions = [queue.EventRevision(f"e{i}", cal.at(i / 100), "u") for i in range(EVENT_STARTS_KEEP + 1)]
    queue.commit_tick(KEY, [], None, event_revisions=revisions)
    stored = _stored()
    assert len(stored) == EVENT_STARTS_KEEP and f"e{EVENT_STARTS_KEEP}" not in stored


def test_past_events_are_dropped_and_unwatching_forgets_them(cal):
    queue.commit_tick(KEY, [], None, event_revisions=[
        queue.EventRevision("past", (hermes_now() - timedelta(days=3)).isoformat(), "u"),
        queue.EventRevision("e1", cal.at(0), "u")])
    assert list(_stored()) == ["e1"]
    account = WatchAccount.parse("googlecalendar/cal@conn_2")
    stop_watching(account)
    assert read_state(event_starts_key(KEY)) is None
    start_watching(account)
    assert _stored() == {}


def test_the_same_revision_twice_in_one_push_batch_keeps_where_it_was(cal, portal):
    """A delivery repeated in one batch (a created and an updated trigger for one edit) is one row,
    and the copy after the first never takes back the move the first found."""
    cal.set("e1", 0)
    _tick()
    moved = cal.set("e1", 1)
    assert _push(portal, moved, dict(moved)) == 1
    assert _moved()[f"e1:{moved['updated']}"] == cal.at(0)
    cal.set("e1", 2)
    again = cal.events["e1"]
    assert _push(portal, {"event_id": "e1"}, {"event_id": "e1", "updated_at": again["updated"]}) == 1  # both read
    assert _moved()[f"e1:{again['updated']}"] == cal.at(1)


def test_a_push_judged_before_a_pull_commits_a_newer_revision_is_not_queued(cal, portal, monkeypatch):
    """A→B→C: the push read B while the pull, meanwhile, committed C (moved from A). Whether B is stale
    is decided where it commits, against C, never against the A both runs read: B is not queued, C keeps
    its move, and the last seen start stays C's."""
    cal.set("e1", 0)
    _tick()
    b = cal.set("e1", 1)
    c = cal.set("e1", 2)
    real = push.commit_tick

    def pull_first(*args, **kwargs):
        _tick()  # the pull lists C and commits it while the push holds B
        return real(*args, **kwargs)

    monkeypatch.setattr(push, "commit_tick", pull_first)
    assert _push(portal, b) == 0
    assert f"e1:{b['updated']}" not in _rows("e1")
    assert _moved()[f"e1:{c['updated']}"] == cal.at(0)
    assert _stored()["e1"][:2] == [cal.at(2), c["updated"]]


def test_a_pull_committing_after_a_push_of_a_newer_revision_queues_no_stale_row(cal, portal, monkeypatch):
    """The other order: the pull listed B, then a push committed C before the pull did. B is not queued,
    and its baseline note (filtered or not) never replaces C as last seen."""
    cal.set("e1", 0)
    _tick()
    b = cal.set("e1", 1)
    c = dict(cal.events["e1"], updated=cal.stamp(), start={"dateTime": cal.at(2)})
    real = pull.commit_tick

    def push_first(*args, **kwargs):
        assert _push(portal, c) == 1  # C moved from A
        return real(*args, **kwargs)

    monkeypatch.setattr(pull, "commit_tick", push_first)
    _tick()
    assert f"e1:{b['updated']}" not in _rows("e1")
    assert _moved()[f"e1:{c['updated']}"] == cal.at(0)
    assert _stored()["e1"][:2] == [cal.at(2), c["updated"]]


def test_a_filtered_baseline_note_is_judged_in_the_same_transaction(cal, portal, monkeypatch):
    """An event a pull only notes (outside the window) and a push committing its newer revision
    meanwhile: the late note neither replaces the newer start nor makes the push's move vanish."""
    _tick()
    far = cal.set("far", 20 * 24)
    near = dict(far, updated=cal.stamp(), start={"dateTime": cal.at(1)}, end={"dateTime": cal.at(2)})
    real = pull.commit_tick

    def push_first(*args, **kwargs):
        _push(portal, near)
        return real(*args, **kwargs)

    monkeypatch.setattr(pull, "commit_tick", push_first)
    _tick()  # the pull lists "far" (filtered) and commits after the push
    assert _stored()["far"][:2] == [cal.at(1), near["updated"]]
    monkeypatch.setattr(pull, "commit_tick", real)
    later = cal.events["far"] = dict(near, updated=cal.stamp(), start={"dateTime": cal.at(3)},
                                     end={"dateTime": cal.at(4)})
    _tick()
    assert _moved()[f"far:{later['updated']}"] == cal.at(1)


FAR = 20 * 24  # hours: past the calendar watcher's 14-day window


@pytest.mark.parametrize("via", ["pull", "push"])
def test_an_upcoming_meeting_moved_past_the_window_still_reaches_triage(cal, portal, via):
    """Today's meeting postponed three weeks: its new start alone is outside the window, but it was
    upcoming where Hermes last saw it, so the change is queued saying where it was (judged against the
    start saved at commit, for the pull and the push alike)."""
    cal.set("e1", 0)
    _tick()
    revision = cal.set("e1", FAR)
    if via == "pull":
        _tick()
    else:
        assert _push(portal, {"event_id": "e1", "updated_at": revision["updated"]}) == 1
    assert _moved() == {f"e1:{revision['updated']}": cal.at(0)}
    assert _stored()["e1"][0] == cal.at(FAR)


@pytest.mark.parametrize("via", ["pull", "push"])
def test_distant_events_that_were_never_upcoming_stay_filtered(cal, portal, via):
    """Only a move out of the window is let through: a distant event first seen, or one moved between two
    distant starts, is still dropped (its revision is noted for a later move)."""
    cal.set("far", FAR)
    _tick()
    moved, new = cal.set("far", FAR + 48), cal.set("new", FAR)
    if via == "pull":
        _tick()
    else:
        assert _push(portal, {"event_id": "far", "updated_at": moved["updated"]},
                     {"event_id": "new", "updated_at": new["updated"]}) == 0
    assert _moved() == {}
    assert _stored()["far"][0] == cal.at(FAR + 48) and _stored()["new"][0] == cal.at(FAR)


def _state(name: str) -> dict:
    """A side listing's saved state (``moved_out`` / ``window_slice``)."""
    row = read_state(f"{name}:{KEY}")
    return json.loads(row[0]) if row else {}


def test_the_poll_requests_are_bounded_and_share_one_whole_second_window(cal):
    """The exact production requests. The first tick reads only the window (no ``updatedMin``: the
    seed). Later ticks: the window feed (changed since the cursor, starting before the window's end,
    occurrences expanded, cancellations shown); the listing past it (changed since its own cursor,
    ending past the same window end, series unexpanded, no ``timeMax``); and the slice the window rolled
    over since the last read (starting in it, expanded, no ``updatedMin``). One whole-second window end
    for all three, though the tick's clock has microseconds."""
    first = cal.tick_now(micros=0)
    pull.run_watch_tick(WatchAccount.parse("googlecalendar/cal@conn_2"), now=first.replace(microsecond=654321))
    (seed,) = cal.lists
    horizon0 = (first + timedelta(days=14)).isoformat()
    assert seed == {"calendarId": "primary", "timeMin": first.isoformat(), "timeMax": horizon0,
                    "singleEvents": True, "showDeleted": True, "maxResults": 100}
    cal.lists.clear()
    second = cal.tick_now(micros=0)
    pull.run_watch_tick(WatchAccount.parse("googlecalendar/cal@conn_2"), now=second.replace(microsecond=999999))
    window, beyond, rolled = cal.lists
    horizon = (second + timedelta(days=14)).isoformat()
    assert window == {"calendarId": "primary", "updatedMin": first.isoformat(), "timeMin": second.isoformat(),
                      "timeMax": horizon, "singleEvents": True, "showDeleted": True, "maxResults": 100}
    assert beyond == {"calendarId": "primary", "updatedMin": first.isoformat(), "timeMin": horizon,
                      "singleEvents": False, "maxResults": 100}
    assert rolled == {"calendarId": "primary", "timeMin": horizon0, "timeMax": horizon,
                      "singleEvents": True, "maxResults": 100}


def test_an_event_starting_exactly_at_the_window_end_is_judged_by_the_requested_end(cal):
    """The window feed's ``timeMax`` excludes a start at the window's end and the listing past it
    includes it: the filter judges by that same whole second (not the tick's clock with microseconds),
    so a meeting moved to exactly that instant is still a move out of the window."""
    cal.set("e1", 0)
    _tick()
    now = cal.tick_now()
    edge = cal.events["e1"] = dict(cal.events["e1"], updated=cal.stamp(),
                                   start={"dateTime": (now + timedelta(days=14)).isoformat()},
                                   end={"dateTime": (now + timedelta(days=14, hours=1)).isoformat()})
    cal.clock = now - timedelta(seconds=1)  # the next tick runs at ``now`` (with microseconds)
    pull.run_watch_tick(WatchAccount.parse("googlecalendar/cal@conn_2"), now=now.replace(microsecond=500000))
    assert _moved() == {f"e1:{edge['updated']}": cal.at(0)}


@pytest.mark.parametrize("trouble", ["equal stamps", "no order"])
def test_the_listing_past_the_window_resumes_by_page_and_never_skips_or_stalls(cal, monkeypatch, trouble):
    """More moves past the window than one tick reads, all stamped the same instant (a bulk import) or
    listed in no particular order: the listing continues from its own saved page with its query
    frozen, and only its finished read moves its cursor. Each move is queued once, with where it was."""
    for i in range(7):
        cal.set(f"e{i}", i)
    _tick()
    _tick()
    if trouble == "equal stamps":
        cal.stamp_frozen = cal.stamp()
    revisions = [cal.set(f"e{i}", FAR + i) for i in range(7)]
    monkeypatch.setattr(pull, "_MAX_PAGES", 1)
    cal.page_size = 3
    ticks = [_tick() for _ in range(3)]
    assert [t.queued for t in ticks] == [3, 3, 1]
    moved_lists = [args for args in cal.lists if args.get("singleEvents") is False][-3:]
    assert [a.get("pageToken") for a in moved_lists] == [None, "tok3", "tok6"]
    assert len({(a["updatedMin"], a["timeMin"]) for a in moved_lists}) == 1  # one frozen query
    assert _moved() == {f"e{i}:{r['updated']}": cal.at(i) for i, r in enumerate(revisions)}
    assert "values" not in _state("moved_out")  # finished: its cursor moved to its query's start
    started = datetime.fromisoformat(moved_lists[0]["timeMin"]) - timedelta(days=14)
    assert _state("moved_out")["cursor"] == started.isoformat()


def test_live_edit_on_a_resumed_page_uses_the_prior_start_in_todays_window(cal, monkeypatch):
    cal.set("a", 14 * 24)  # initially just outside the window
    _tick()
    monkeypatch.setattr(pull, "_MAX_PAGES", 1)
    cal.page_size = 1
    for name in ("z", "y", "x"):
        cal.set(name, FAR)
    _tick()
    cal.clock += timedelta(hours=5)
    _tick()  # the rolling slice now knows a's start
    moved = cal.set("a", FAR)
    _tick()
    _tick()  # final page of the original query includes the live edit
    assert _moved()[f"a:{moved['updated']}"] == cal.at(14 * 24)


def test_a_failed_listing_past_the_window_never_blocks_the_windows_changes(cal, monkeypatch):
    """The listing past the window fails: the window's own changes are still queued and its cursor moves;
    a fresh listing is asked again next tick and a resumed one starts its frozen query over."""
    cal.set("e1", 0)
    cal.set("e2", 1)
    _tick()  # Fail on the first incremental read, before the side listing has a cursor of its own.
    cal.fail = {"moved_out"}
    moved, near = cal.set("e1", FAR), cal.set("e2", 2)
    result = _tick()
    assert result.queued == 1 and _moved() == {f"e2:{near['updated']}": cal.at(1)}
    cal.fail = set()
    _tick()
    assert _moved()[f"e1:{moved['updated']}"] == cal.at(0)
    monkeypatch.setattr(pull, "_MAX_PAGES", 1)
    cal.page_size = 1
    cal.set("e3", FAR + 3)  # never upcoming: filtered
    moved_e2 = cal.set("e2", FAR + 2)
    _tick()
    frozen = _state("moved_out")
    assert frozen.get("page") == "tok1"
    cal.fail = {"moved_out"}
    _tick()
    assert _state("moved_out")["values"] == frozen["values"] and not _state("moved_out").get("page")
    cal.fail, cal.page_size = set(), 0
    _tick()
    assert _moved()[f"e2:{moved_e2['updated']}"] == cal.at(2)


def test_a_whole_series_moved_past_the_window_is_one_move_from_its_first_upcoming_occurrence(cal):
    """A weekly meeting whose saved occurrences were upcoming is moved past the window as a whole: one
    row for the series, saying where its first upcoming occurrence was (matched by the occurrences' own
    ``recurringEventId``); none per occurrence. A series with no saved upcoming occurrence (unrelated,
    or a split's new series under its own id) is not linked to anything and stays filtered."""
    cal.set_series("weekly", 1)
    cal.set_series("other", FAR + 24)  # never in the window
    _tick()
    assert {"weekly_1", "weekly_169"} <= set(_stored()) and "weekly_337" not in _stored()
    moved = cal.set_series("weekly", FAR)
    cal.set_series("other", FAR + 48)
    split = cal.set_series("weekly-split", FAR + 1)  # a "this and following" split: a new series id
    result = _tick()
    assert _moved() == {f"weekly:{moved['updated']}": cal.at(1)}
    assert result.queued == 1 and result.filtered == 2
    assert "weekly_1" not in _stored() and "weekly_169" not in _stored()  # no longer there
    assert f"weekly-split:{split['updated']}" not in _moved()
    again = _tick()
    assert again.queued == 0 and len(_moved()) == 1  # the same move is never told twice


def test_an_unedited_event_the_window_rolls_over_is_noted_so_its_later_move_says_where_it_was(cal):
    """An event 20 days out, never edited: the seed does not read it and no ``updatedMin`` feed ever
    lists it. When the rolling window reaches it, the slice notes it (no row, nothing told), so its
    later postponement past the window is queued saying where it was."""
    cal.set("far", FAR)
    _tick()
    assert "far" not in _stored()
    cal.clock += timedelta(days=7)  # the window now reaches it
    result = _tick()
    assert _stored()["far"][0] == cal.at(FAR) and result.queued == 0 and _moved() == {}
    moved = cal.set("far", FAR + 21 * 24)
    _tick()
    assert _moved() == {f"far:{moved['updated']}": cal.at(FAR)}


def test_a_moved_occurrence_never_seen_says_where_its_series_had_it(cal):
    """An occurrence Hermes never saw (its start was not kept) moved past the window: where it was is its
    own ``originalStartTime``, the series' record of it, so the move is still queued, saying so."""
    cal.set_series("weekly", 1)
    _tick()
    delete_state(event_starts_key(KEY))  # its saved start lost
    occurrence = cal.events["weekly_169"] = dict(cal.events["weekly_169"], updated=cal.stamp(), _moved=True,
                                               start={"dateTime": cal.at(FAR)}, end={"dateTime": cal.at(FAR + 1)})
    _tick()
    assert _moved() == {f"weekly_169:{occurrence['updated']}": cal.at(1 + 7 * 24)}


def test_a_stale_revision_the_commit_drops_counts_as_filtered(cal, portal, monkeypatch):
    cal.set("e1", 0)
    _tick()
    b = cal.set("e1", 1)
    c = dict(cal.events["e1"], updated=cal.stamp(), start={"dateTime": cal.at(2)})
    real = pull.commit_tick

    def push_first(*args, **kwargs):
        assert _push(portal, c) == 1
        return real(*args, **kwargs)

    monkeypatch.setattr(pull, "commit_tick", push_first)
    result = _tick()  # lists B, which the push's C made stale
    assert f"e1:{b['updated']}" not in _rows("e1") and result.queued == 0 and result.filtered == 1


@pytest.mark.parametrize("tombstones", ["start", "no start"])
def test_a_series_move_listed_after_its_old_occurrences_cancellations_is_still_one_move(cal, tombstones):
    """The window feed lists the moved series' old occurrences as cancelled (with or without their
    start) before the listing past the window brings the series itself: the move is judged against the
    starts saved before this run, so it is still one row from the first upcoming occurrence, and those
    cancellations are that move, not rows of their own."""
    cal.set_series("weekly", 1)
    _tick()
    moved = cal.set_series("weekly", FAR, tombstones=tombstones)
    _tick()
    assert _moved() == {f"weekly:{moved['updated']}": cal.at(1)}
    assert not any(c.kind == "event_cancelled" for c in list_changes(None, limit=100))


def test_an_exception_pulled_into_the_window_is_no_evidence_of_a_series_move(cal):
    """A series that starts past the window, one occurrence pulled forward into it (its
    ``originalStartTime`` past the window): renaming the series moves nothing, so no move is told, and
    the pulled-forward occurrence keeps its saved start."""
    cal.set_series("late", FAR)
    pulled = cal.events[f"late_{FAR}"] = dict(cal.events[f"late_{FAR}"], _moved=True,
                                             start={"dateTime": cal.at(2)}, end={"dateTime": cal.at(2.5)})
    _tick()
    assert _stored()[f"late_{FAR}"][0] == cal.at(2)
    cal.touch_series("late")
    result = _tick()
    assert _moved() == {} and result.queued == 0
    assert _stored()[f"late_{FAR}"][:2] == [cal.at(2), pulled["updated"]]


def test_a_real_series_move_keeps_its_exceptions(cal):
    """The series moves past the window: its regular occurrences are the move and are forgotten; an
    occurrence already moved on its own (an exception, its start off its original slot), untouched by
    the series' move, keeps its saved start."""
    cal.set_series("weekly", 1)
    exception = cal.events["weekly_169"] = dict(cal.events["weekly_169"], _moved=True,
                                                start={"dateTime": cal.at(30)}, end={"dateTime": cal.at(30.5)})
    _tick()
    moved = cal.set_series("weekly", FAR)
    cal.events["weekly_169"] = exception  # the provider keeps the exception as it was
    _tick()
    assert _moved() == {f"weekly:{moved['updated']}": cal.at(1)}
    assert _stored()["weekly_169"][0] == cal.at(30) and "weekly_1" not in _stored()


def test_the_rolling_slice_only_seeds_and_never_takes_a_move_before_its_change_is_read(cal, monkeypatch):
    """A seen meeting moved inside the window while the window feed's backlog has not reached its change:
    the slice the window rolled over lists it at its new start first. The slice only seeds events
    Hermes never saw, so when the change is read it still says where the meeting was."""
    cal.set("e1", 0)
    _tick()
    _tick()
    for n in range(4):
        cal.set(f"f{n}", 60 + n)  # changed too, listed before e1 (the fake lists ids in reverse order)
    cal.clock += timedelta(days=2)  # the window's end rolls two days
    moved = cal.set("e1", 14 * 24 + 24)  # now inside the window, in the slice it rolled over
    monkeypatch.setattr(pull, "_MAX_PAGES", 1)
    cal.page_size = 2
    for _ in range(4):
        _tick()
    assert _moved()[f"e1:{moved['updated']}"] == cal.at(0)


@pytest.mark.parametrize("legacy", ["start only", "two fields", "three fields"])
def test_saved_starts_in_earlier_formats_are_read_and_still_written_in_three_fields(cal, legacy):
    """Saved starts from earlier versions (a start alone; start and revision; start, revision and
    cancelled) are read, and what is written stays three fields, so an earlier version still reads it;
    which series an occurrence belongs to is kept beside them."""
    from awareness.queue import write_state

    cal.set("e1", 0)
    cal.set_series("weekly", 1)
    _tick()
    stored = _stored()
    old = {"start only": stored["e1"][0], "two fields": stored["e1"][:2], "three fields": stored["e1"][:3]}[legacy]
    write_state(event_starts_key(KEY), json.dumps({**stored, "e1": old}))
    moved = cal.set("e1", 2)
    _tick()
    assert _moved()[f"e1:{moved['updated']}"] == cal.at(0)
    assert all(len(v) <= 3 for v in _stored().values())
    assert json.loads(read_state(f"event_series:{KEY}")[0])["weekly_1"][0] == "weekly"


@pytest.mark.parametrize("order", ["exception first", "series first"])
@pytest.mark.parametrize("freshness", ["fresh", "stale"])
def test_an_occurrence_made_an_exception_in_the_same_run_as_its_series_move_keeps_its_own_move(cal, order, freshness):
    """In one run, a regular occurrence is moved on its own (now an exception) and the whole series is
    moved past the window, in either order: that occurrence is neither the series' evidence nor
    forgotten. Its own row says where it was, its new start is kept, and the series moves from its
    earliest remaining regular occurrence. A late revision older than the saved one is stale in either
    order: never queued, the occurrence still regular, and the series moves from it."""
    from awareness.queue import Change, EventRevision, commit_tick

    cal.set_series("weekly", 1)
    _tick()
    saved = _stored()["weekly_1"]
    horizon = (hermes_now() + timedelta(days=14)).isoformat()
    updated = "2000-01-01T00:00:00.000Z" if freshness == "stale" else cal.stamp()
    series_updated = cal.stamp()
    exception = EventRevision("weekly_1", cal.at(30), updated, item_id=f"weekly_1:{updated}", series="weekly",
                              original_start=cal.at(1))
    series = EventRevision("weekly", cal.at(FAR), series_updated, item_id=f"weekly:{series_updated}",
                           moved_out_of=horizon, recurring=True)
    revisions = [series, exception] if order == "series first" else [exception, series]
    changes = [Change(app="googlecalendar", item_id=r.item_id, kind="event", summary={}) for r in revisions]
    dropped: set[str] = set()
    queued = commit_tick(KEY, changes, None, event_revisions=revisions, dropped=dropped)
    if freshness == "stale":
        assert queued == 1 and dropped == {f"weekly_1:{updated}"}
        assert _moved() == {f"weekly:{series_updated}": cal.at(1)}
        assert "weekly_1" not in _stored()
        return
    assert queued == 2 and dropped == set()
    assert _moved() == {f"weekly:{series_updated}": cal.at(169), f"weekly_1:{updated}": cal.at(1)}
    assert _stored()["weekly_1"][:2] == [cal.at(30), updated] != saved[:2]
    assert "weekly_169" not in _stored()


@pytest.mark.parametrize("edit", ["edited", "cancelled"])
def test_an_occurrence_read_before_its_series_moved_but_committed_after_never_returns(cal, portal, monkeypatch, edit):
    """A pull reads an occurrence's edit (or cancellation) at its slot; meanwhile a push commits the whole
    series moved past the window, which forgets that occurrence. The pull's older revision, committed
    afterward, is superseded by the saved series (its slot is before the series' first start, its
    revision no newer): not queued, and the meeting is not saved back at its old slot."""
    cal.set_series("weekly", 1)
    _tick()
    status = "cancelled" if edit == "cancelled" else "confirmed"
    old = cal.events["weekly_1"] = dict(cal.events["weekly_1"], updated=cal.stamp(), summary="Agenda", status=status)
    real = pull.commit_tick

    def push_first(*args, **kwargs):
        moved = cal.set_series("weekly", FAR)
        assert _push(portal, {"event_id": "weekly", "updated_at": moved["updated"]}) == 1
        return real(*args, **kwargs)

    monkeypatch.setattr(pull, "commit_tick", push_first)
    _tick()
    assert _rows("weekly_1") == {} and f"weekly_1:{old['updated']}" not in _moved()
    assert "weekly_1" not in _stored() and "weekly_169" not in _stored()
    assert list(_moved().values()) == [cal.at(1)]  # the series' one move


@pytest.mark.parametrize("mode", ["separate commits", "master first", "master last"])
def test_a_moved_series_supersedes_only_its_older_regular_occurrences(cal, mode):
    """A series moved past the window supersedes its old regular occurrences no newer than it, judged
    against its newest master whether the move was committed before (separate commits) or arrives in the
    same batch, before or after them: an older regular one (saved, never seen, or with no revision at
    all, older than any), one only seeded by the rolling slice and the move's own cancellation are the
    move, never queued nor saved. A stale master is never the one judged against. A genuine exception
    (off its slot), a real later cancellation and a regular edit newer than the move are still queued
    and kept in the saved state."""
    from awareness.queue import Change, EventRevision, commit_tick

    original = cal.set_series("weekly", 1)
    _tick()
    # the series' original master as saved (by a push of it): older than the move, newer than the stale one
    commit_tick(KEY, [], None, event_revisions=[EventRevision("weekly", cal.at(1), original["updated"], recurring=True)])
    assert {"weekly", "weekly_1", "weekly_169"} <= set(_stored())
    before, horizon = cal.stamp(), (hermes_now() + timedelta(days=14)).isoformat()
    series_updated = cal.stamp()
    series = EventRevision("weekly", cal.at(FAR), series_updated, item_id=f"weekly:{series_updated}",
                           moved_out_of=horizon, recurring=True)
    stale_master = EventRevision("weekly", cal.at(1), "2000-01-01T00:00:00.000Z", item_id="weekly:2000")
    after = cal.stamp()

    def occurrence(slot: float, start: float, updated: str, **extra) -> EventRevision:
        return EventRevision(f"weekly_{int(slot)}", cal.at(start), updated, item_id=f"weekly_{int(slot)}:{updated}",
                             series="weekly", original_start=cal.at(slot), **extra)

    stale = occurrence(1, 1, before)  # saved, regular, older than the move
    unseen = occurrence(50, 50, before)  # a slot never seen
    unknown = occurrence(60, 60, "")  # no revision: older than any
    assert not queue.revision_newer(unknown.updated, series_updated)
    tombstone = occurrence(120, 120, series_updated, cancelled=True)
    seeded = dataclasses.replace(occurrence(337, 337, before), item_id=None, seed_only=True)
    exception = occurrence(85, 30, before)
    later = occurrence(253, 253, after, cancelled=True)
    newer = occurrence(169, 169, after)  # saved, regular, edited after the move
    revisions = [stale, unseen, unknown, tombstone, seeded, exception, later, newer, stale_master]
    if mode == "separate commits":
        assert commit_tick(KEY, [Change(app="googlecalendar", item_id=series.item_id, kind="event", summary={})],
                           None, event_revisions=[series]) == 1
    else:
        revisions = [series, *revisions] if mode == "master first" else [*revisions, series]
    changes = [Change(app="googlecalendar", item_id=r.item_id, kind="event", summary={}) for r in revisions if r.item_id]
    dropped: set[str] = set()
    queued = commit_tick(KEY, changes, None, event_revisions=revisions, dropped=dropped)
    assert queued == (3 if mode == "separate commits" else 4)
    assert dropped == {stale.item_id, unseen.item_id, unknown.item_id, tombstone.item_id, stale_master.item_id}
    assert _moved()[series.item_id] == cal.at(1)
    stored = _stored()
    assert {"weekly_1", "weekly_50", "weekly_60", "weekly_120", "weekly_337"}.isdisjoint(stored)
    assert stored["weekly"][:2] == [cal.at(FAR), series_updated]
    assert stored["weekly_85"][0] == cal.at(30) and stored["weekly_253"][2] is True
    assert stored["weekly_169"][:2] == [cal.at(169), after]


def test_a_series_shifted_inside_the_window_then_moved_out_moves_from_its_current_first_slot(cal, portal):
    """A pushed master shifts the weekly meeting later inside the window; its old first slot's
    cancellation is superseded (not queued) and the slot is no longer saved. When the series later moves
    past the window, the move says where its current first occurrence was, never the slot the earlier
    master already dropped."""
    cal.set_series("weekly", 1)
    _tick()
    shifted = cal.set_series("weekly", 24, tombstones="start")
    _push(portal, {"event_id": "weekly", "updated_at": shifted["updated"]})
    _tick()  # the window feed lists the old slots' cancellations and the new occurrences
    assert "weekly_24" in _stored() and "weekly_1" not in _stored()  # the slot the shift dropped is gone
    moved = cal.set_series("weekly", FAR)
    _tick()
    assert _moved()[f"weekly:{moved['updated']}"] == cal.at(24)


def _cancel_occurrence(cal: Cal, event_id: str) -> dict:
    """One occurrence cancelled on its own, listed as the provider's stub: ``id``, ``updated``,
    ``recurringEventId`` and ``originalStartTime``, no ``start``/``end`` (nor organizer, title)."""
    old = cal.events[event_id]
    stub = {"id": event_id, "status": "cancelled", "updated": cal.stamp(), "recurringEventId": old["recurringEventId"],
            "originalStartTime": dict(old["originalStartTime"])}
    cal.events[event_id] = {**stub, "_bound_start": old["start"]["dateTime"], "_bound_end": old["end"]["dateTime"]}
    return stub


@pytest.mark.parametrize("via", ["pull", "push"])
def test_an_upcoming_occurrence_cancelled_on_its_own_without_its_start_is_queued(cal, portal, via):
    """The stub carries no start: where it was is its saved start (else its ``originalStartTime``), so
    the cancellation is queued saying when the meeting was, and the cancelled slot stays saved, so an
    edit from before it, delivered late, is never queued."""
    cal.set_series("weekly", 1)
    _tick()
    before = dict(cal.events["weekly_1"], updated=cal.stamp(), summary="Renamed")
    stub = _cancel_occurrence(cal, "weekly_1")
    if via == "pull":
        assert _tick().queued == 1
    else:
        assert _push(portal, stub) == 1
    row = next(c for c in list_changes(None, limit=100) if c.item_id == f"weekly_1:{stub['updated']}")
    assert row.kind == "event_cancelled" and row.summary.get("start") == cal.at(1)
    assert _stored()["weekly_1"] == [cal.at(1), stub["updated"], True]
    assert _push(portal, before) == 0  # older than the cancellation
    assert _tick().queued == 0  # never told twice


def test_a_startless_cancellation_is_judged_where_the_occurrence_last_was(cal, portal):
    """An exception's saved start, not its series slot, says where it was: one pulled into the window
    from past it is told; one already moved past the window (its slot still upcoming) is not; one never
    seen is judged by its ``originalStartTime``, and a past slot is never told."""
    cal.set_series("weekly", 1, count=4)
    cal.events["weekly_505"] = dict(cal.events["weekly_505"], updated=cal.stamp(), _moved=True,
                                    start={"dateTime": cal.at(30)}, end={"dateTime": cal.at(31)})
    _tick()
    cal.events["weekly_169"] = dict(cal.events["weekly_169"], updated=cal.stamp(), _moved=True,
                                    start={"dateTime": cal.at(FAR + 300)}, end={"dateTime": cal.at(FAR + 301)})
    _tick()
    assert _stored()["weekly_169"][0] == cal.at(FAR + 300)
    pulled_in, moved_out = _cancel_occurrence(cal, "weekly_505"), _cancel_occurrence(cal, "weekly_169")
    unseen = {"id": "ghost_9", "status": "cancelled", "updated": cal.stamp(), "recurringEventId": "ghost",
              "originalStartTime": {"dateTime": cal.at(5)}}
    past = {"id": "ghost_0", "status": "cancelled", "updated": cal.stamp(), "recurringEventId": "ghost",
            "originalStartTime": {"dateTime": cal.at(-48)}}
    assert _push(portal, pulled_in, moved_out, unseen, past) == 2
    kinds = {c.item_id: c.summary.get("start") for c in list_changes(None, limit=100) if c.kind == "event_cancelled"}
    assert kinds == {f"weekly_505:{pulled_in['updated']}": cal.at(30), f"ghost_9:{unseen['updated']}": cal.at(5)}


def _own_series(cal: Cal, series_id: str, first: float, count: int = 3, every: float = 7 * 24) -> None:
    """A series the user organizes: each occurrence says so, as the provider lists it."""
    cal.set_series(series_id, first, count=count, every=every)
    for event in cal.events.values():
        if event.get("recurringEventId") == series_id:
            event["organizer"] = {"email": "me@example.com", "self": True}


def _sparse(cal: Cal, event_id: str, series: str, original: dict | None) -> dict:
    stub = {"id": event_id, "status": "cancelled", "updated": cal.stamp(), "recurringEventId": series}
    return {**stub, "originalStartTime": original} if original else stub


def _cancelled_rows() -> dict[str, str]:
    return {c.item_id: c.summary.get("start", "") for c in list_changes(None, limit=500) if c.kind == "event_cancelled"}


@pytest.mark.parametrize("via", ["pull", "push"])
def test_a_sparse_cancellation_of_the_users_own_meeting_is_never_an_alert(cal, portal, via):
    """The user's own meetings are filtered but their starts are saved; a cancellation stub says
    nothing of its organizer, so who organizes it is kept from what was seen (an occurrence, or another
    occurrence of the same series), and the user's own cancellation is never queued as news."""
    _own_series(cal, "mine", 1, count=5, every=24)
    _tick()
    assert _rows("mine_1") == {} and "mine_1" in _stored()
    seen = _cancel_occurrence(cal, "mine_25")
    unseen = _sparse(cal, "mine_99", "mine", {"dateTime": cal.at(99)})  # an occurrence never listed
    if via == "pull":
        cal.events["mine_99"] = {**unseen, "_bound_start": cal.at(99), "_bound_end": cal.at(99.5)}
        assert _tick().queued == 0
    else:
        assert _push(portal, seen, unseen) == 0
    assert _cancelled_rows() == {}
    own = json.loads(read_state(f"event_series:{KEY}")[0])
    assert set(own[":own"]["ids"]) <= set(_stored()) | {"mine"}  # bounded by the kept starts


def test_ownership_follows_accepted_revisions_only(cal, portal):
    """An event handed to the user becomes theirs (no alert for its cancellation); one handed away is
    someone else's again (alerted); a late older revision never changes who owns it."""
    cal.set("given", 2, organizer={"email": "a@example.com"})
    cal.set("taken", 3, organizer={"email": "me@example.com", "self": True})
    _tick()
    older_taken = dict(cal.events["taken"])
    cal.set("given", 2, organizer={"email": "me@example.com", "self": True})
    cal.set("taken", 3, organizer={"email": "b@example.com"})
    _tick()
    assert _push(portal, older_taken) == 0  # stale: keeps "taken" someone else's
    given = {"id": "given", "status": "cancelled", "updated": cal.stamp()}
    taken = {"id": "taken", "status": "cancelled", "updated": cal.stamp()}
    assert _push(portal, given, taken) == 1
    assert _cancelled_rows() == {f"taken:{taken['updated']}": cal.at(3)}


def test_sparse_cancellation_controls_all_day_and_missing_slot(cal, portal):
    """Someone else's meetings: an all-day slot today is still upcoming, yesterday's is not; a stub with
    no slot and no saved start is never guessed, one with a saved start is told at it; ownership kept
    beside the series index never turns into an occurrence for any reader."""
    cal.set("solo", 4)
    _tick()
    today, yesterday = hermes_now().date(), hermes_now().date() - timedelta(days=1)
    stubs = [_sparse(cal, "day_1", "day", {"date": today.isoformat()}),
             _sparse(cal, "day_0", "day", {"date": yesterday.isoformat()}),
             _sparse(cal, "lost_1", "lost", None),
             {"id": "solo", "status": "cancelled", "updated": cal.stamp()}]
    assert _push(portal, *stubs) == 2
    assert _cancelled_rows() == {f"day_1:{stubs[0]['updated']}": today.isoformat(),
                                 f"solo:{stubs[3]['updated']}": cal.at(4)}
    _own_series(cal, "mine", 1)
    _tick()
    raw = read_state(f"event_series:{KEY}")[0]
    _known, occurrences = queue._load_starts(read_state(event_starts_key(KEY))[0], raw)
    assert ":own" not in occurrences and all(len(v) <= 3 for v in _stored().values())


def _cancelled_titles() -> dict[str, str]:
    return {c.item_id: c.title for c in list_changes(None, limit=500) if c.kind == "event_cancelled"}


@pytest.mark.parametrize("via", ["pull", "push"])
def test_a_sparse_cancellation_is_named_by_the_title_last_seen(cal, portal, via):
    """A stub carries no title: the row is named by the event's title as last seen (its latest accepted
    revision, so a rename counts), else by its series' title, read from the bounded event retention with
    no extra read; a meeting never seen is named by when it was, never left untitled."""
    cal.set_series("weekly", 1)
    cal.set("solo", 4)
    _tick()
    cal.set("solo", 4)  # renamed, then cancelled: the newest title names it
    cal.events["solo"]["summary"] = "Budget review"
    _tick()
    seen = _cancel_occurrence(cal, "weekly_1")
    sibling = _sparse(cal, "weekly_9", "weekly", {"dateTime": cal.at(9)})  # its series is known, it never was
    ghost = _sparse(cal, "ghost_5", "ghost", {"dateTime": cal.at(5)})
    solo = {"id": "solo", "status": "cancelled", "updated": cal.stamp()}
    if via == "pull":
        for stub, at in ((sibling, 9), (ghost, 5)):
            cal.events[stub["id"]] = {**stub, "_bound_start": cal.at(at), "_bound_end": cal.at(at + 0.5)}
        cal.events["solo"] = {**solo, "_bound_start": cal.at(4), "_bound_end": cal.at(4.5)}
        assert _tick().queued == 4
    else:
        assert _push(portal, seen, sibling, ghost, solo) == 4
    titles = _cancelled_titles()
    assert titles[f"weekly_1:{seen['updated']}"] == "Weekly"
    assert titles[f"weekly_9:{sibling['updated']}"] == "Weekly"
    assert titles[f"solo:{solo['updated']}"] == "Budget review"
    assert titles[f"ghost_5:{ghost['updated']}"] == _unavailable(cal.at(5))
    row = next(c for c in list_changes(None, limit=500) if c.item_id == f"weekly_1:{seen['updated']}")
    assert row.summary["start"] == cal.at(1)  # the slot is still told beside the name


def test_kept_titles_are_bounded_by_the_kept_events(cal, portal, monkeypatch):
    """Titles ride in the series index's reserved entry, only for kept events and their series: the
    starts keep the three-field format every version reads, no reader takes the entry for an
    occurrence, and an event dropped from the starts drops its title."""
    monkeypatch.setattr(queue, "EVENT_STARTS_KEEP", 1)
    cal.set_series("weekly", 1)
    cal.set("late", 100)
    _tick()
    raw = read_state(f"event_series:{KEY}")[0]
    titles = json.loads(raw)[":titles"]
    kept = set(_stored())
    assert kept == {"weekly_1"} and titles["by_id"] == {"weekly_1": "Weekly"}  # "late" was dropped
    assert set(titles["series"]) == {"weekly"} and titles["series"]["weekly"][0] == "Weekly"
    _known, occurrences = queue._load_starts(read_state(event_starts_key(KEY))[0], raw)
    assert ":titles" not in occurrences and all(len(v) <= 3 for v in _stored().values())


def _unavailable(start: str) -> str:
    """The fallback name: when it was, with its offset kept."""
    return f"Cancelled meeting at {datetime.fromisoformat(start).isoformat(timespec='minutes').replace('T', ' ')}" \
        " (title unavailable)"


def _rename_series(cal: Cal, series_id: str, title: str) -> str:
    """A rename of the whole series: its own item and every regular occurrence, one revision."""
    updated = cal.stamp()
    cal.series[series_id] = {**cal.series[series_id], "summary": title, "updated": updated}
    for key, event in cal.events.items():
        if event.get("recurringEventId") == series_id and event["status"] != "cancelled" and not event.get("_moved"):
            cal.events[key] = {**event, "summary": title, "updated": updated}
    return updated


def _sibling(cal: Cal, series: str, event_id: str, at: float) -> dict:
    """A stub of an occurrence never listed, readable by the pull too."""
    stub = _sparse(cal, event_id, series, {"dateTime": cal.at(at)})
    cal.events[event_id] = {**stub, "_bound_start": cal.at(at), "_bound_end": cal.at(at + 0.5)}
    return stub


@pytest.mark.parametrize("via", ["pull", "push"])
def test_an_unseen_sibling_is_named_by_the_series_as_renamed(cal, portal, via):
    """The series' name is its current one: a rename after the first sighting names a later stub of an
    occurrence never seen, and an older revision delivered late (stale) never takes the name back."""
    cal.set_series("daily", 1, count=5, every=24)
    _tick()
    old_occurrence = dict(cal.events["daily_25"])
    _rename_series(cal, "daily", "Standup v2")
    _tick()
    assert _push(portal, old_occurrence) == 0  # stale: never the series' name again
    stub = _sibling(cal, "daily", "daily_9", 9)
    if via == "pull":
        assert _tick().queued == 1
    else:
        assert _push(portal, stub) == 1
    assert _cancelled_titles() == {f"daily_9:{stub['updated']}": "Standup v2"}


@pytest.mark.parametrize("via", ["pull", "push"])
def test_a_custom_exception_names_only_itself(cal, portal, via):
    """An occurrence given its own title (kept at its slot, or moved) names itself, never its siblings:
    an unseen sibling is named by what the series' regular occurrences agree on."""
    cal.set_series("daily", 1, count=5, every=24)
    # Listed first (the fake lists by id, descending): the first title seen is the exception's own.
    cal.events["daily_97"] = dict(cal.events["daily_97"], summary="Offsite edition", updated=cal.stamp())
    cal.events["daily_73"] = dict(cal.events["daily_73"], summary="Moved and renamed", updated=cal.stamp(),
                                  _moved=True, start={"dateTime": cal.at(80)}, end={"dateTime": cal.at(81)})
    _tick()
    own, moved = _cancel_occurrence(cal, "daily_97"), _cancel_occurrence(cal, "daily_73")
    stub = _sibling(cal, "daily", "daily_9", 9)
    if via == "pull":
        assert _tick().queued == 3
    else:
        assert _push(portal, own, moved, stub) == 3
    assert _cancelled_titles() == {f"daily_97:{own['updated']}": "Offsite edition",
                                   f"daily_73:{moved['updated']}": "Moved and renamed",
                                   f"daily_9:{stub['updated']}": "Weekly"}


def test_ambiguous_series_evidence_names_no_sibling():
    """Regular occurrences of one revision that disagree on the title are no evidence: never a guess."""
    known, occurrences, titles = {}, {}, queue._Titles()
    at = "2030-01-0{}T10:00:00+00:00"
    revisions = [queue.EventRevision(event_id=f"s_{n}", start=at.format(n), updated="2029-12-01T00:00:00Z",
                                     series="s", original_start=at.format(n), title=title)
                 for n, title in ((1, "A"), (2, "B"), (3, "A"))]
    queue._judge_revisions(known, occurrences, revisions, "2029-12-02T00:00:00+00:00", set(), titles)
    assert titles.name("s_9", "s") == "" and titles.name("s_2", "s") == "B"  # never a guess; its own kept
    titles.series["s"] = ("A", "2029-11-01T00:00:00Z", False)  # an older name, as saved
    queue._judge_revisions({}, {}, revisions, "2029-12-02T00:00:00+00:00", set(), titles)
    assert titles.name("s_9", "s") == ""  # the newer disagreement clears it


def test_a_legacy_or_blank_title_falls_back_to_when_it_was(cal, portal):
    """Retention saved before titles were kept, or a title of whitespace only, names the cancellation by
    its slot (offset kept) as unavailable, never blank."""
    cal.set("old", 4)
    cal.set("blank", 6, summary="   ")
    _tick()
    raw = json.loads(read_state(f"event_series:{KEY}")[0])
    raw.pop(":titles", None)  # as an earlier version saved it
    queue.write_state(f"event_series:{KEY}", json.dumps(raw))
    old = {"id": "old", "status": "cancelled", "updated": cal.stamp()}
    blank = {"id": "blank", "status": "cancelled", "updated": cal.stamp(), "summary": "  "}
    assert _push(portal, old, blank) == 2
    assert _cancelled_titles() == {f"old:{old['updated']}": _unavailable(cal.at(4)),
                                   f"blank:{blank['updated']}": _unavailable(cal.at(6))}


def test_duplicate_push_copies_of_one_occurrence_never_name_the_series(cal, portal):
    """The same occurrence delivered twice (one custom exception, two push copies of its revision) is
    one event, never two siblings agreeing: its title stays its own, the series keeps its name."""
    cal.set_series("daily", 1, count=5, every=24)
    _tick()
    custom = dict(cal.events["daily_49"], summary="Offsite edition", updated=cal.stamp())
    cal.events["daily_49"] = custom
    assert _push(portal, dict(custom), dict(custom)) == 1  # one row: both copies are one revision
    stub = _sibling(cal, "daily", "daily_9", 9)
    assert _push(portal, stub) == 1
    assert _cancelled_titles() == {f"daily_9:{stub['updated']}": "Weekly"}


def test_two_distinct_occurrences_of_one_revision_name_the_series(cal, portal):
    """Two different regular occurrences pushed at one revision, agreeing, are the series' new name; a
    conflict between distinct ones (another series) leaves it unknown, never a guess."""
    cal.set_series("daily", 1, count=5, every=24)
    cal.set_series("other", 2, count=5, every=24)
    _tick()
    updated = cal.stamp()
    renamed = [dict(cal.events[k], summary="Standup v2", updated=updated) for k in ("daily_25", "daily_49")]
    split = [dict(cal.events["other_26"], summary="A", updated=updated),
             dict(cal.events["other_50"], summary="B", updated=updated)]
    assert _push(portal, *renamed, *split) == 4
    stubs = [_sibling(cal, "daily", "daily_9", 9), _sibling(cal, "other", "other_10", 10)]
    assert _push(portal, *stubs) == 2
    assert _cancelled_titles() == {f"daily_9:{stubs[0]['updated']}": "Standup v2",
                                   f"other_10:{stubs[1]['updated']}": _unavailable(cal.at(10))}
