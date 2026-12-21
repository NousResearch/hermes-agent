"""A moved event says where it was: the start Hermes last saw for it on this account, from the feed or
a push, never a guess. The starts are saved in the same transaction as the queued rows and the
cursor, so a run stopped before it commits leaves nothing half-done and its retry still says where
the event was. An older revision never overwrites a newer one; an event never seen at another start
(or forgotten) carries no ``moved_from``."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta

import pytest

from awareness import pull, push, queue
from awareness.consent import WatchAccount, set_watching
from awareness.queue import EVENT_STARTS_KEEP, event_starts_key, list_changes, read_state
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
    ``orderBy=updated`` and ``maxResults`` pages, so only what the production request reaches is seen."""

    def __init__(self) -> None:
        now = hermes_now().replace(microsecond=0)
        # Edits before the first tick are older than its catch-up: the seed queues none of them.
        self.clock = now - timedelta(hours=3)
        self.base = (now + timedelta(hours=3)).replace(minute=0, second=0)
        self.events: dict[str, dict] = {}
        self.lists: list[dict] = []
        self.page_size = 0  # a page the server cuts shorter than maxResults
        self.newest_first = False  # a server not honouring orderBy=updated

    def at(self, hours: float) -> str:
        return (self.base + timedelta(hours=hours)).isoformat()

    def stamp(self) -> str:
        self.clock += timedelta(seconds=1)
        return self.clock.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    def tick_now(self):
        self.clock = max(self.clock + timedelta(seconds=1), hermes_now().replace(microsecond=0))
        return self.clock

    def set(self, event_id: str, hours: float, status: str = "confirmed") -> dict:
        self.events[event_id] = {"id": event_id, "status": status, "summary": "1:1", "updated": self.stamp(),
                                 "start": {"dateTime": self.at(hours)},
                                 "end": {"dateTime": self.at(hours + 0.5)}}
        return dict(self.events[event_id])

    def _listed(self, args: dict) -> list[dict]:
        def when(value: str) -> datetime:
            return datetime.fromisoformat(value)

        found = []
        for event in self.events.values():
            if args.get("updatedMin") and when(event["updated"]) < when(args["updatedMin"]):
                continue
            if args.get("timeMin") and when(event["end"]["dateTime"]) <= when(args["timeMin"]):
                continue
            if args.get("timeMax") and when(event["start"]["dateTime"]) >= when(args["timeMax"]):
                continue
            if event["status"] == "cancelled" and not args.get("showDeleted"):
                continue
            found.append(event)
        if args.get("orderBy") == "updated":
            found.sort(key=lambda e: when(e["updated"]), reverse=self.newest_first)
        return found

    def read(self, request, *, connect_mcp: bool = False) -> dict:
        if request.tool == "GOOGLECALENDAR_EVENTS_LIST":
            args = dict(request.arguments)
            self.lists.append(args)
            found, size = self._listed(args), int(args.get("maxResults") or 250)
            size = min(size, self.page_size) if self.page_size else size
            offset = int(args.get("pageToken") or 0)
            page = {"items": [dict(e) for e in found[offset:offset + size]]}
            if offset + size < len(found):
                page["nextPageToken"] = str(offset + size)
            return {"response": {"data": page}}
        return {"response": {"data": self.events[request.arguments["event_id"]]}}


@pytest.fixture
def cal(portal, monkeypatch):
    c = Cal()
    monkeypatch.setattr(pull, "connector_read", c.read)
    monkeypatch.setattr(sys.modules[__name__], "_CAL", [c])
    set_watching(WatchAccount.parse("googlecalendar/cal@conn_2"), True)
    ensure_watcher_job(WatchAccount.parse("googlecalendar/cal@conn_2"))
    return c


_CAL: list = []


def _tick():
    return pull.run_watch_tick(WatchAccount.parse("googlecalendar/cal@conn_2"), now=_CAL[-1].tick_now())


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
    assert _stored()["e1"][1:] == [cancelled["updated"], True]  # kept as cancelled, at that revision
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


def test_the_poll_requests_stay_bounded_and_the_seed_reads_only_the_window(cal):
    """The production requests: every tick's feed is the window (``timeMax`` = horizon, recurring
    events expanded); a tick with a cursor adds one listing of events changed since it that now end
    past the window, unexpanded (a series is one item) and oldest change first; the first tick has no
    cursor, so it reads only the window."""
    _tick()
    (seed,) = cal.lists
    assert seed["timeMax"] and seed["singleEvents"] is True and "updatedMin" not in seed
    cal.lists.clear()
    _tick()
    window, beyond = cal.lists
    assert window["updatedMin"] and window["timeMax"] == beyond["timeMin"] and window["singleEvents"] is True
    assert beyond["updatedMin"] == window["updatedMin"] and "timeMax" not in beyond
    assert beyond["singleEvents"] is False and beyond["orderBy"] == "updated"


def test_moves_past_the_window_page_and_the_cursor_waits_for_what_was_not_read(cal, monkeypatch):
    """More moved-out changes than one tick's pages: the cursor moves only to the last change read in
    full, the next tick continues from there, and each move is queued once. Distant events never
    upcoming count as filtered, a postponed upcoming meeting does not."""
    for i in range(6):
        cal.set(f"e{i}", i)
    _tick()
    first = _tick()
    assert first.filtered == 0 and first.queued == 0
    revisions = [cal.set(f"e{i}", FAR + i) for i in range(6)]  # one second apart, oldest first
    monkeypatch.setattr(pull, "_MAX_PAGES", 1)
    cal.page_size = 4  # Google may return fewer than maxResults per page
    partial = _tick()
    assert partial.queued == 4 and partial.filtered == 0
    assert partial.cursor < revisions[4]["updated"].replace(".000Z", "+00:00")
    rest = _tick()
    assert rest.queued == 2
    assert _moved() == {f"e{i}:{r['updated']}": cal.at(i) for i, r in enumerate(revisions)}
    cal.set("never", FAR)
    assert _tick().filtered == 1 and not any(key.startswith("never:") for key in _moved())


def test_an_unfinished_moved_out_listing_out_of_order_keeps_the_cursor(cal, monkeypatch):
    """A listing cut short whose stamps did not come oldest first may have older changes still unread:
    the cursor stays where it was, so the next tick reads them; nothing is skipped."""
    for i in range(3):
        cal.set(f"e{i}", i)
    _tick()
    before = _tick().cursor
    revisions = [cal.set(f"e{i}", FAR + i) for i in range(3)]
    monkeypatch.setattr(pull, "_MAX_PAGES", 1)
    cal.page_size, cal.newest_first = 2, True
    assert _tick().cursor == before
    cal.page_size = 0
    _tick()
    assert _moved() == {f"e{i}:{r['updated']}": cal.at(i) for i, r in enumerate(revisions)}
