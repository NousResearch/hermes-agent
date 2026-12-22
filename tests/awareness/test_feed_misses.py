"""A feed answer that says the read can never work as asked ends the stall it would cause, and only
that one: a Gmail message deleted after its history listed it is handled history, and a Calendar
cursor older than Google keeps changes for (410 ``updatedMinTooLongAgo``) restarts that listing from a
recent lower bound and tells the user changes in the gap may have been missed. A temporary failure
still keeps everything for the next tick to retry."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from awareness import notices, pull, queue
from awareness.consent import WatchAccount, set_watching
from awareness.watch_jobs import ensure_watcher_job
from awareness.queue import commit_tick, list_changes, moved_out_key, read_cursor, read_state, resume_key, write_state
from tests.awareness import test_calendar_moves as moves
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest

portal = moves.portal

_DELETED = ('<HttpError 404 when requesting https://gmail.googleapis.com/gmail/v1/users/me/messages/m0 returned '
            '"Requested entity was not found.". Details: "[{\'message\': \'Requested entity was not found.\', '
            '\'domain\': \'global\', \'reason\': \'notFound\'}]">')
_EXPIRED = ('<HttpError 410 when requesting https://www.googleapis.com/calendar/v3/calendars/primary/events '
            'returned "The requested minimum modification time lies too far in the past.". Details: '
            '"[{\'domain\': \'calendar\', \'reason\': \'updatedMinTooLongAgo\'}]">')
_OLD = "2020-01-01T00:00:00+00:00"


# --- Gmail: a message deleted between its history listing and its detail read -------------------

def _gmail(fail: dict[str, str], *, deleted: frozenset[str] = frozenset(), expired_before: int = 0,
           history_fails: str = "", profile: object = "1", flaky: int = 0):
    """A Gmail account: history after ``start_history_id`` 0 adds m0 and m1 (and records ``deleted`` as
    deleted); a start id under ``expired_before`` is past the kept history (404); ``history_fails``
    answers every history read; ``profile`` is the current history id, or an error message; the first
    ``flaky`` history reads from a start id under 1 answer a passing 404."""
    details: list[str] = []
    now_ms = int(pull._hermes_now().timestamp() * 1000)
    passing = [flaky]

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        args = request.arguments
        if request.tool == "GMAIL_LIST_HISTORY":
            start = int(args["start_history_id"])
            if start < 1 and passing[0] > 0:
                passing[0] -= 1
                raise ConnectorReadError(Failure.failed, _DELETED)
            if history_fails or start < expired_before:
                raise ConnectorReadError(Failure.failed, history_fails or _DELETED)
            if args["history_types"] == ["messageDeleted"]:
                history = [{"id": "1", "messagesDeleted": [{"message": {"id": m}} for m in sorted(deleted)]}]
            else:
                history = [{"id": "1", "messagesAdded": [{"message": {"id": "m0"}}, {"message": {"id": "m1"}}]}]
            return {"response": {"data": {"history": history if start < 1 else [], "historyId": max(start, 1)}}}
        if request.tool == "GMAIL_GET_PROFILE":
            if not str(profile).isdigit():
                raise ConnectorReadError(Failure.failed, str(profile))
            return {"response": {"data": {"historyId": profile}}}
        if request.tool == "GMAIL_FETCH_EMAILS":  # the inbox now: one mail of 10 minutes ago, one of 5 hours
            return {"response": {"data": {"messages": [
                {"id": "recent", "internalDate": str(now_ms - 600_000)},
                {"id": "old", "internalDate": str(now_ms - 5 * 3_600_000)}]}}}
        if request.tool == "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID":
            mid = args["message_id"]
            details.append(mid)
            if mid in fail:
                raise ConnectorReadError(Failure.failed, fail[mid])
            return {"response": {"data": {"id": mid, "labelIds": ["INBOX"],
                                          "payload": {"headers": [{"name": "Subject", "value": "hi"}]}}}}
        raise AssertionError(request.tool)

    return read, details


@pytest.fixture
def gmail():
    set_watching(WatchAccount.parse("gmail"), True)
    commit_tick("gmail", [], "0")
    return WatchAccount.parse("gmail")


def _queued() -> list[str]:
    return sorted(c.item_id for c in list_changes(None, limit=1000))


def test_a_message_deleted_before_its_detail_read_is_handled_and_newer_mail_still_arrives(gmail, monkeypatch):
    read, details = _gmail({"m0": _DELETED}, deleted=frozenset({"m0"}))
    monkeypatch.setattr(pull, "connector_read", read)
    pull.run_watch_tick(gmail)
    assert _queued() == ["m1"] and read_cursor("gmail") == "1"
    pull.run_watch_tick(gmail)
    assert details == ["m0", "m1"]  # never asked for again


@pytest.mark.parametrize("case", ["every_detail", "every_history", "profile_down"])
def test_a_not_found_gmail_never_records_as_deleted_skips_nothing(gmail, monkeypatch, case):
    """The same "not found" for the whole mailbox, or an expired history whose recovery read failed
    for the moment: nothing is skipped or restarted, the cursor stays and no gap is told."""
    read, _ = {"every_detail": lambda: _gmail({"m0": _DELETED, "m1": _DELETED}),
               "every_history": lambda: _gmail({}, history_fails=_DELETED, profile="50"),
               "profile_down": lambda: _gmail({}, expired_before=40, profile="the gmail backend answered 503")}[case]()
    monkeypatch.setattr(pull, "connector_read", read)
    with pytest.raises(pull.WatcherBroken):
        pull.run_watch_tick(gmail)
    assert _queued() == [] and read_cursor("gmail") == "0" and notices.due_coverage_gaps() == []


@pytest.mark.parametrize("age", [timedelta(days=9), timedelta(minutes=30)])
def test_an_expired_gmail_history_starts_over_from_the_recent_window_and_tells_the_user(gmail, monkeypatch, age):
    """The bootstrap reads only the newest INBOX mail (10 at most), so mail since the old cursor was
    saved may be missed right up to the restart, however recent the cursor was."""
    saved = (pull._hermes_now() - age).isoformat()
    with queue.transaction() as conn:
        conn.execute("UPDATE awareness_cursors SET updated_at=? WHERE account='gmail'", (saved,))
    commit_tick("gmail", [], "0")  # a later tick that did not move the cursor: its history is still unread
    read, _ = _gmail({}, expired_before=40, profile="50")
    monkeypatch.setattr(pull, "connector_read", read)
    restarted = pull._hermes_now() - timedelta(seconds=1)
    pull.run_watch_tick(gmail)
    assert _queued() == ["recent"] and read_cursor("gmail") == "50"  # the last two hours, as a new watch
    [gap] = notices.due_coverage_gaps()
    assert gap.since == saved and datetime.fromisoformat(gap.until) >= restarted
    pull.run_watch_tick(gmail)  # reads on from the provider's cursor
    assert read_cursor("gmail") == "50"


def test_a_passing_not_found_of_a_working_gmail_history_does_not_start_over(gmail, monkeypatch):
    """The old cursor's 404 once, while the current one works: asked again, the old cursor works, so
    nothing restarts and no gap is told; the tick keeps its cursor and the next reads the mail."""
    read, _ = _gmail({}, profile="50", flaky=1)
    monkeypatch.setattr(pull, "connector_read", read)
    with pytest.raises(pull.WatcherBroken):
        pull.run_watch_tick(gmail)
    assert _queued() == [] and read_cursor("gmail") == "0" and notices.due_coverage_gaps() == []
    pull.run_watch_tick(gmail)
    assert _queued() == ["m0", "m1"] and read_cursor("gmail") == "1"


def test_a_temporary_detail_failure_still_keeps_the_cursor_for_a_retry(gmail, monkeypatch):
    read, _ = _gmail({"m0": "PROVIDER_ERROR: the gmail backend answered 503"})
    monkeypatch.setattr(pull, "connector_read", read)
    with pytest.raises(pull.WatcherBroken):
        pull.run_watch_tick(gmail)
    assert _queued() == [] and read_cursor("gmail") == "0"
    read, _ = _gmail({})
    monkeypatch.setattr(pull, "connector_read", read)
    pull.run_watch_tick(gmail)
    assert _queued() == ["m0", "m1"] and read_cursor("gmail") == "1"


def test_only_a_vendor_not_found_answer_is_a_missing_item():
    assert pull.missing_item(ConnectorReadError(Failure.failed, _DELETED))
    for failure, message in ((Failure.refused, _DELETED), (Failure.failed, "tool gateway request failed with status 404"),
                             (Failure.failed, "MCP server 'g' is not connected (failed)."),
                             (Failure.not_signed_in, "Requested entity was not found.")):
        assert not pull.missing_item(ConnectorReadError(failure, message))


# --- Calendar: a cursor older than Google keeps changes for -------------------------------------

@pytest.fixture
def cal(portal, monkeypatch):
    """The watched calendar of ``test_calendar_moves``, its ticks sharing its clock."""
    c = moves.Cal()
    monkeypatch.setattr(pull, "connector_read", c.read)
    monkeypatch.setattr(moves, "_CAL", [c])
    account = WatchAccount.parse("googlecalendar/cal@conn_2")
    set_watching(account, True)
    ensure_watcher_job(account)
    return c


class _Expiring:
    """Google's answer to an ``updatedMin`` older than its change history: 410 for that listing."""

    def __init__(self, c: moves.Cal, monkeypatch) -> None:
        self.c, self.real = c, c.read
        self.limit = timedelta(days=20)
        self.transient: set[str] = set()
        monkeypatch.setattr(pull, "connector_read", self.read)

    def read(self, request, *, connect_mcp: bool = False) -> dict:
        since = request.arguments.get("updatedMin")
        name = "moved_out" if request.arguments.get("singleEvents") is False else "window"
        if since and name in self.transient:
            raise ConnectorReadError(Failure.failed, f"the {name} listing answered 503")
        if since and datetime.fromisoformat(since) < moves.hermes_now() - self.limit:
            raise ConnectorReadError(Failure.failed, _EXPIRED)
        return self.real(request, connect_mcp=connect_mcp)


def _expire_cursors(*, frozen: bool = False) -> None:
    commit_tick(moves.KEY, [], _OLD)
    state = {"cursor": _OLD}
    if frozen:
        state.update(values={"cursor": _OLD, "now": _OLD, "horizon": "2020-01-15T00:00:00+00:00"}, page="P2")
    write_state(moved_out_key(moves.KEY), json.dumps(state))


def _side_cursor() -> dict:
    return json.loads(read_state(moved_out_key(moves.KEY))[0])


def _gap() -> dict:
    row = read_state(queue.coverage_gap_key(moves.KEY))
    return json.loads(row[0]) if row else {}


@pytest.mark.parametrize("frozen", [False, True], ids=["fresh", "frozen"])
def test_an_expired_calendar_cursor_restarts_both_listings_from_a_recent_bound(cal, monkeypatch, frozen):
    feed = _Expiring(cal, monkeypatch)
    cal.set("e1", 0)
    moves._tick()
    _expire_cursors(frozen=frozen)
    edited = cal.set("e2", 1)  # changed after the recent bound: still a change
    cal.lists.clear()
    result = moves._tick()
    since = [a.get("updatedMin") for a in cal.lists if a.get("updatedMin")]
    assert since and all(datetime.fromisoformat(s) >= moves.hermes_now() - feed.limit for s in since)
    assert result.cursor and result.cursor != _OLD and read_cursor(moves.KEY) == result.cursor
    assert _side_cursor().get("cursor") != _OLD and "page" not in _side_cursor()
    assert f"e2:{edited['updated']}" in {c.item_id for c in list_changes(None, limit=100)}
    assert _gap()["since"] == _OLD  # the user is told what may have been missed
    cal.lists.clear()
    moves._tick()  # the next tick reads on normally
    assert all(datetime.fromisoformat(a["updatedMin"]) >= moves.hermes_now() - feed.limit
               for a in cal.lists if a.get("updatedMin"))


def test_an_expired_moved_out_cursor_alone_restarts_from_the_window_feed_cursor(cal, monkeypatch):
    """The window feed read on while the moved-out listing kept failing: only that listing restarts."""
    feed = _Expiring(cal, monkeypatch)
    cal.set("e1", 0)
    moves._tick()
    moves._tick()
    main = read_cursor(moves.KEY)
    write_state(moved_out_key(moves.KEY), json.dumps({"cursor": _OLD}))
    moves._tick()
    assert _side_cursor()["cursor"] != _OLD and datetime.fromisoformat(_side_cursor()["cursor"]) >= \
        moves.hermes_now() - feed.limit
    assert _gap() and _gap()["since"] == _OLD and _gap()["until"] == main


@pytest.mark.parametrize("interrupt", ["pause", "crash"])
def test_an_expired_side_cursor_interrupted_before_the_commit_still_tells_its_gap(cal, monkeypatch, interrupt):
    """A tick stopped between the side listing's restart and its commit keeps the expired cursor, so
    the next tick meets the expiry again and the user is still told what may have been missed."""
    _Expiring(cal, monkeypatch)
    cal.set("e1", 0)
    moves._tick()
    moves._tick()
    write_state(moved_out_key(moves.KEY), json.dumps({"cursor": _OLD}))
    real_side, real_commit, held = pull.read_side_listings, pull.commit_tick, {"paused": False}

    def crashed(*args, **kwargs):
        raise RuntimeError("process died")

    def side_then_interrupt(*args, **kwargs):
        listings = real_side(*args, **kwargs)
        if interrupt == "pause":
            held["paused"] = True
        else:
            monkeypatch.setattr(pull, "commit_tick", crashed)
        return listings

    real_paused = pull.paused
    monkeypatch.setattr(pull, "paused", lambda key: held["paused"] or real_paused(key))
    monkeypatch.setattr(pull, "read_side_listings", side_then_interrupt)
    if interrupt == "crash":
        with pytest.raises(RuntimeError):
            moves._tick()
    else:
        moves._tick()
    assert _side_cursor()["cursor"] == _OLD and not _gap()  # nothing of the stopped tick was kept
    held["paused"] = False
    monkeypatch.setattr(pull, "read_side_listings", real_side)
    monkeypatch.setattr(pull, "commit_tick", real_commit)
    moves._tick()
    assert _side_cursor()["cursor"] != _OLD and _gap()["since"] == _OLD


def test_a_restarted_window_feed_keeps_the_backlog_its_restart_began(cal, monkeypatch):
    """An expired window cursor restarts from a recent bound; when that read runs out of pages, the
    new backlog survives the commit and later ticks continue it to the end."""
    _Expiring(cal, monkeypatch)
    cal.set("e1", 0)
    moves._tick()
    moves._tick()
    commit_tick(moves.KEY, [], _OLD)
    edited = [cal.set(f"n{i}", i + 1) for i in range(5)]
    monkeypatch.setattr(pull, "_MAX_PAGES", 1)
    cal.page_size = 2
    moves._tick()
    assert read_state(resume_key(moves.KEY)) is not None and _gap()["since"] == _OLD
    for _ in range(3):
        moves._tick()
    queued = {c.item_id for c in list_changes(None, limit=100)}
    assert {f"n{i}:{e['updated']}" for i, e in enumerate(edited)} <= queued
    assert read_state(resume_key(moves.KEY)) is None  # finished


def test_a_temporary_calendar_failure_keeps_its_cursors(cal, monkeypatch):
    feed = _Expiring(cal, monkeypatch)
    cal.set("e1", 0)
    moves._tick()
    moves._tick()  # the side listings' own cursors exist from the second tick on
    cursor = read_cursor(moves.KEY)
    feed.transient = {"window"}
    with pytest.raises(pull.WatcherBroken):
        moves._tick()
    assert read_cursor(moves.KEY) == cursor and not _gap()
    feed.transient = {"moved_out"}
    side = _side_cursor()
    moves._tick()
    assert _side_cursor()["cursor"] == side["cursor"] and not _gap()  # retried next tick from where it was


def test_the_gap_notice_names_the_account_and_the_window(cal, monkeypatch):
    _Expiring(cal, monkeypatch)
    moves._tick()
    _expire_cursors()
    moves._tick()
    gaps = notices.due_coverage_gaps()
    assert [g.account for g in gaps] == [moves.KEY]
    text = notices.gap_notice_text(gaps)
    assert "may have been missed" in text and ("2020-01-01" in text or "2019-12-31" in text)
    assert notices.gap_notice_headline(gaps).startswith("Hermes may have missed changes in")
    notices.clear_coverage_gaps(gaps)
    assert notices.due_coverage_gaps() == []
