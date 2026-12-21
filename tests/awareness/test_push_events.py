"""Behaviour contract for pushed changes (hermes-portal #2566): watching an account mirrors the
consent to the Portal when it has event push, a gateway without it (404) leaves pull alone, pushed
events land in the same queue rows as pulled ones (deduped by provider id), the events cursor is
per profile and saved after the rows, and nothing pushed starts a turn by itself."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from awareness import accounts, pull, push
from awareness.consent import WatchAccount, watched_accounts
from awareness.queue import ChangeState, commit_tick, list_changes, read_cursor
from awareness.watch_jobs import run_watch_job, start_watching, stop_watching
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.read_request import ReadRequest


class FakePortal:
    """The #2566 routes: PUT/DELETE accounts/{id}/watch and GET events?cursor=&wait=, built from
    packages/contracts/src/connectors/events.ts. ``enabled=False`` answers 404 like a gateway
    without WATCH_EVENTS."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.events: list[dict] = []
        self.watched: set[str] = set()
        self.calls: list[tuple[str, str]] = []

    def add(self, connector: str, connection_id: str, data: dict) -> None:
        self.events.append({"cursor": str(len(self.events) + 1), "connectionId": connection_id,
                            "connector": connector, "triggerSlug": "T", "occurredAt": None,
                            "receivedAt": "2026-12-07T10:00:00.000Z", "data": data})

    def request(self, method: str, url: str, *, headers=None, json=None, timeout=None) -> Any:
        parsed = urlparse(url)
        path = parsed.path.removeprefix("/v1/connectors/")
        self.calls.append((method, path))
        if not self.enabled:
            return _Response(404, {"error": "Not found"})
        if path == "events" and method == "GET":
            query = parse_qs(parsed.query)
            after = int(query["cursor"][0])
            assert 0 <= int(query["wait"][0]) <= 25 and timeout >= int(query["wait"][0])
            page = [e for e in self.events if int(e["cursor"]) > after][:100]
            return _Response(200, {"events": page, "cursor": page[-1]["cursor"] if page else str(after)})
        if path.startswith("accounts/") and path.endswith("/watch"):
            connection_id = path.split("/")[1]
            (self.watched.add if method == "PUT" else self.watched.discard)(connection_id)
            on = method == "PUT"
            return _Response(200, {"connectionId": connection_id, "connector": "gmail", "watched": on,
                                   "triggers": [{"slug": "GMAIL_NEW_GMAIL_MESSAGE", "type": "webhook",
                                                 "fallbackReason": None, "pollingIntervalMinutes": None}] if on else []})
        return _Response(404, {"error": "Not found"})


class _Response:
    def __init__(self, status: int, body: dict) -> None:
        self.status_code, self._body, self.headers = status, body, {}

    def json(self) -> dict:
        return self._body


@pytest.fixture
def portal(monkeypatch, portal_rows):
    fake = FakePortal()
    client = ConnectorClient(transport=fake, endpoint_resolver=lambda: "https://gateway.test",
                             header_provider=lambda _url: {"Authorization": "Bearer t"})
    monkeypatch.setattr(push, "_client", lambda: client)
    portal_rows.extend([{"connector": "gmail", "connectionId": "conn_1", "alias": "work"},
                        {"connector": "googlecalendar", "connectionId": "conn_2", "alias": "cal"},
                        {"connector": "slack", "connectionId": "conn_3", "alias": "team"}])
    pulled: list[str] = []

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        pulled.append(request.tool)
        if request.tool == "GMAIL_LIST_HISTORY":  # the pull sees m1 too, plus m2
            return {"response": {"data": {"historyId": "12", "history": [
                {"id": "11", "messagesAdded": [{"message": {"id": "m1"}}, {"message": {"id": "m2"}}]}]}}}
        return {"response": {"data": {"id": request.arguments["message_id"], "labelIds": ["INBOX"],
                                      "payload": {"headers": [{"name": "Subject", "value": "pulled"}]}}}}

    monkeypatch.setattr(pull, "connector_read", read)
    return SimpleNamespace(fake=fake, pulled=pulled)


def _watch() -> dict:
    account = WatchAccount.parse("gmail/work@conn_1")
    job, mode = start_watching(account)
    commit_tick(account.key, [], "10")
    assert mode == "webhook"
    return job


def test_watching_mirrors_consent_and_stopping_withdraws_it(portal):
    _watch()
    assert portal.fake.watched == {"conn_1"}
    stop_watching(WatchAccount.parse("gmail/work"))
    assert portal.fake.watched == set()


def test_pushed_events_join_the_pulled_queue_once_and_start_no_turn(portal, monkeypatch):
    job = _watch()
    portal.fake.add("gmail", "conn_1", {"messageId": "m1", "sender": "Dana <dana@acme.example>",
                                        "subject": "Prod is down", "labelIds": ["INBOX", "UNREAD"]})
    portal.fake.add("gmail", "conn_1", {"messageId": "p9", "labelIds": ["SPAM"]})  # the filter drops it
    portal.fake.add("gmail", "conn_other", {"messageId": "x1"})  # not a watched account
    woke: list[Any] = []
    monkeypatch.setattr("awareness.wake.run_wake", lambda *a, **k: woke.append(a))
    assert run_watch_job(job, "gmail@conn_1") == (True, "")
    rows = {c.item_id: c for c in list_changes(None, limit=100)}
    assert sorted(rows) == ["m1", "m2"]  # m1 pushed then pulled: one row; p9 filtered; x1 not ours
    assert all(c.state is ChangeState.new for c in rows.values()) and woke == []  # waits for triage
    assert read_cursor(push.EVENTS_CURSOR) == "3"


FETCH = "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID"
GENUINE = [{"name": "Authentication-Results", "value": "mx.google.com; dmarc=pass header.from=acme.example"},
           {"name": "From", "value": "Dana <dana@acme.example>"}, {"name": "Subject", "value": "Prod is down"}]


def _mail_reads(monkeypatch, headers=GENUINE, *, fail: frozenset = frozenset(), answer_as: dict | None = None) -> list:
    """The watched account's own Gmail reads: each detail read answers the message by id (from
    ``answer_as`` when it names another), with ``headers``; ``fail`` ids answer a failed read."""
    from tools.connectors.read_request import ConnectorReadError, Failure

    reads: list = []

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        reads.append((request.tool, request.account, dict(request.arguments)))
        if request.tool == "GMAIL_LIST_HISTORY":
            return {"response": {"data": {"historyId": "12", "history": []}}}
        message_id = request.arguments["message_id"]
        if message_id in fail:
            raise ConnectorReadError(Failure.failed, "404 not found")
        return {"response": {"data": {"id": (answer_as or {}).get(message_id, message_id), "threadId": "t1",
                                      "labelIds": ["INBOX", "UNREAD"], "messageText": "Can you look now?",
                                      "payload": {"headers": headers}}}}

    monkeypatch.setattr(pull, "connector_read", read)
    return reads


def test_pushed_mail_is_read_by_its_id_and_queued_at_once_with_its_sender_check(portal, monkeypatch):
    """hermes-portal #2566's Gmail push carries no Authentication-Results, so it was never queued and
    push saved no latency. The pushed id is now read at once (the watcher's read path, the watched
    account's own name, format full): the row's sender check, text and labels come from that read, and
    the pull, listing the same message later, reads nothing more for it."""
    job = _watch()
    reads = _mail_reads(monkeypatch)
    portal.fake.add("gmail", "conn_1", {"messageId": "m1", "labelIds": ["INBOX", "UNREAD"]})
    assert run_watch_job(job, "gmail@conn_1") == (True, "")
    (row,) = list_changes(None, limit=100)
    assert (row.item_id, row.source.value, row.state) == ("m1", "push", ChangeState.new)
    assert row.summary["dmarc_pass"] == "acme.example" and row.summary["from"] == "Dana <dana@acme.example>"
    assert row.summary["body_excerpt"] == "Can you look now?" and row.summary["thread"] == "t1"
    assert [r for r in reads if r[0] == FETCH] == [
        (FETCH, "work", {"user_id": "me", "message_id": "m1", "format": "full"})]


def test_a_pushed_sender_check_is_never_taken_from_the_delivery(portal, monkeypatch):
    """A pass forged into the pushed payload counts for nothing: the read's headers decide, and a read
    without a pass is an unverified sender (queued like the pulled copy), never a verified one."""
    _watch()
    _mail_reads(monkeypatch, headers=[{"name": "From", "value": "Dana <dana@acme.example>"}])
    portal.fake.add("gmail", "conn_1", {"id": "m1", "label_ids": ["INBOX"], "sender": "Dana <dana@acme.example>",
                                        "payload": {"headers": GENUINE}})
    assert push._commit([dict(e) for e in portal.fake.events], frozenset({"gmail@conn_1"})) == 1
    (row,) = list_changes(None, limit=100)
    assert row.summary["dmarc_pass"] == "" and row.sender_ids == frozenset()


def test_pushed_mail_reads_keep_to_their_budget_and_leave_the_rest_to_the_pull(portal, monkeypatch):
    """One budget per events read: spam, trash and drafts and an already queued message cost no read;
    past the budget (or its time), a failed read, or a read answering another message, nothing is queued
    and the pull, whose own detail budget is untouched, reads it."""
    _watch()
    monkeypatch.setattr(push, "_MAX_PUSH_READS", 3)
    reads = _mail_reads(monkeypatch, fail=frozenset({"n1"}), answer_as={"n2": "other"})
    commit_tick("gmail@conn_1", [pull.Change(app="gmail", item_id="q0", kind="message", summary={})], None)
    for data in ({"id": "q0"}, {"id": "s0", "labelIds": ["SPAM"]}, {"id": "d0", "label_ids": ["DRAFT"]},
                 {"id": "n0"}, {"id": "n1"}, {"id": "n2"}, {"id": "n3"}):
        portal.fake.add("gmail", "conn_1", data)
    assert push._commit([dict(e) for e in portal.fake.events], frozenset({"gmail@conn_1"})) == 1
    assert sorted(c.item_id for c in list_changes(None, limit=100)) == ["n0", "q0"]
    assert [r[2]["message_id"] for r in reads if r[0] == FETCH] == ["n0", "n1", "n2"]  # n3: past the budget
    monkeypatch.setattr(push, "_PUSH_READS_SECONDS", -1.0)
    assert push._commit([dict(e) for e in portal.fake.events], frozenset({"gmail@conn_1"})) == 0
    assert len([r for r in reads if r[0] == FETCH]) == 3  # out of time: nothing read


def test_pushed_mail_of_an_account_that_cannot_be_read_is_left_to_the_pull(portal, monkeypatch):
    """The account is resolved like a watcher tick (its own connection, a name reaching only it): one
    that cannot be resolved costs one attempt, raises nothing, and queues nothing."""
    from awareness.accounts import AccountGone
    from tools.connectors.read_request import Failure

    _watch()
    reads = _mail_reads(monkeypatch)
    attempts: list = []

    def gone(account):
        attempts.append(account.key)
        raise AccountGone(Failure.refused, "not on for this agent")

    monkeypatch.setattr(pull, "readable", gone)
    for message_id in ("m1", "m2"):
        portal.fake.add("gmail", "conn_1", {"id": message_id})
    assert push._commit([dict(e) for e in portal.fake.events], frozenset({"gmail@conn_1"})) == 0
    assert attempts == ["gmail@conn_1"] and reads == [] and list_changes(None, limit=100) == []


@pytest.mark.parametrize("how", ["paused", "stopped", "app turned off"])
def test_mail_pushed_to_a_watch_stopped_mid_read_is_never_fetched(portal, monkeypatch, how):
    """Any watcher's tick reads every account's events: a Gmail watch paused or stopped, or its app
    turned off, while that tick is reading its pushed messages has no further message fetched (not
    merely left out of the queue), though its reader was already resolved for the first one."""
    from cron.jobs import pause_job
    from tools.connectors.gateway import config as gateway_config

    from awareness.consent import set_watching

    job = _watch()
    reads = _mail_reads(monkeypatch)
    real = pull.connector_read
    off: set = set()
    monkeypatch.setattr(gateway_config, "connector_allowed", lambda app: app not in off)

    def read_then_stop(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        answer = real(request, connect_mcp=connect_mcp)
        if how == "paused":
            pause_job(job["id"])
        elif how == "stopped":
            set_watching(WatchAccount.parse("gmail/work@conn_1"), False)
        else:
            off.add("gmail")
        return answer

    monkeypatch.setattr(pull, "connector_read", read_then_stop)
    for message_id in ("m1", "m2", "m3"):
        portal.fake.add("gmail", "conn_1", {"id": message_id})
    assert push._commit([dict(e) for e in portal.fake.events], frozenset({"gmail@conn_1"})) == 0
    assert [r[2]["message_id"] for r in reads if r[0] == FETCH] == ["m1"]
    assert list_changes(None, limit=100) == []


@pytest.mark.parametrize("during", ["poll", "page", "detail"])
def test_pushed_mail_read_across_a_stop_and_a_new_watch_is_neither_fetched_nor_kept(portal, monkeypatch, during):
    """The user stops the watch and watches it again while an events read is out (its long poll, its
    next page, or a message's detail read): what that read began for the stopped watch is never
    fetched further, queued, or recorded as read evidence for the new one."""
    from awareness.watch_jobs import running_watches

    account = WatchAccount.parse("gmail/work@conn_1")
    _watch()
    reads = _mail_reads(monkeypatch)
    real_read, real_request = pull.connector_read, portal.fake.request
    polls: list = []

    def rewatch() -> None:
        stop_watching(account)
        start_watching(account)

    def request(method, url, **kw):
        polled = method == "GET" and "/events" in url
        if polled:
            polls.append(url)
            if (during, len(polls)) in {("poll", 1), ("page", 2)}:
                rewatch()
        answer = real_request(method, url, **kw)
        if polled and len(polls) == 1:
            portal.fake.add("gmail", "conn_1", {"id": "m2"})  # the next page
        return answer

    def read(request, **kw):
        answer = real_read(request, **kw)
        if during == "detail" and request.arguments.get("message_id") == "m1":
            rewatch()
        return answer

    monkeypatch.setattr(portal.fake, "request", request)
    monkeypatch.setattr(pull, "connector_read", read)
    portal.fake.add("gmail", "conn_1", {"id": "m1"})
    push.ingest_events(running_watches(), wait=0)
    fetched = [r[2]["message_id"] for r in reads if r[0] == FETCH]
    assert fetched == {"poll": [], "page": ["m1"], "detail": ["m1"]}[during]
    assert list_changes(None, limit=100) == [] and pull.last_read(account.key) == ""


def test_a_paused_watch_takes_no_pushed_events(portal):
    from cron.jobs import pause_job

    job = _watch()
    pause_job(job["id"])
    headers = [{"name": "Authentication-Results", "value": "mx.example; dmarc=pass header.from=b.example"}]
    portal.fake.add("gmail", "conn_1", {"messageId": "m7", "sender": "a@b.example", "subject": "s",
                                        "labelIds": ["INBOX"], "payload": {"headers": headers}})
    from awareness.watch_jobs import running_watches

    assert running_watches() == frozenset()
    push.ingest_events(running_watches(), wait=0)
    assert read_cursor(push.EVENTS_CURSOR) == "1"  # the event was read
    assert list_changes(None, limit=100) == []  # and not queued: its watcher is paused


def test_a_gateway_without_event_push_leaves_pull_alone(portal):
    portal.fake.enabled = False
    account = WatchAccount.parse("gmail/work@conn_1")
    job, mode = start_watching(account)
    commit_tick(account.key, [], "10")
    assert mode is None
    assert run_watch_job(job, account.key) == (True, "")
    assert sorted(c.item_id for c in list_changes(None, limit=100)) == ["m1", "m2"]
    assert read_cursor(push.EVENTS_CURSOR) is None and [a.key for a in watched_accounts()] == [account.key]


def test_vendor_trigger_payloads_land_on_the_rows_the_pull_keys(portal, monkeypatch):
    """The trigger payloads as the vendor documents them: Gmail snake_case (``id`` is the message id
    the pull keys by, ``label_ids``), Slack's DM channel id as a string, and Calendar's partial
    deliveries (created: ``start_time``; updated: ``updated_at``; cancelled: ``cancelled_at``), whose
    event is read so the row is the pulled revision exactly, never a made-up one. A pushed then
    pulled change is one row; the filters still apply (SPAM, outside the 14-day window)."""
    from datetime import timedelta

    from awareness.watch_jobs import ensure_watcher_job
    from awareness.consent import set_watching
    from awareness.watchers import DEFINITIONS
    from hermes_time import now as hermes_now

    _watch()
    for entry in ("googlecalendar/cal@conn_2", "slack/team@conn_3"):
        set_watching(WatchAccount.parse(entry), True)
        ensure_watcher_job(WatchAccount.parse(entry))
    soon, far = (hermes_now() + timedelta(days=1)).isoformat(), (hermes_now() + timedelta(days=60)).isoformat()
    events = {"e1": {"id": "e1", "updated": "2026-12-07T10:00:01.000Z", "status": "confirmed", "start": {"dateTime": soon}},
              "e2": {"id": "e2", "updated": "2026-12-07T10:05:00.000Z", "status": "confirmed", "start": {"dateTime": soon}},
              "e3": {"id": "e3", "updated": "2026-12-07T10:09:00.000Z", "status": "cancelled", "start": {"dateTime": soon}},
              "e4": {"id": "e4", "updated": "2026-12-07T10:10:00.000Z", "status": "confirmed", "start": {"dateTime": far}}}
    read_events: list[dict] = []

    auth = [{"name": "Authentication-Results", "value": "mx.google.com; dmarc=pass header.from=acme.example"}]

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        if request.tool == "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID":  # the pushed message, read by its id
            assert request.account == "work" and request.arguments["message_id"] == "m1"
            return {"response": {"data": {"id": "m1", "threadId": "t1", "labelIds": ["INBOX", "UNREAD"],
                                          "payload": {"headers": auth}}}}
        assert request.tool == "GOOGLECALENDAR_EVENTS_GET" and request.account == "cal"
        read_events.append(dict(request.arguments))
        found = events.get(request.arguments["event_id"])
        if found is None:
            from tools.connectors.read_request import ConnectorReadError, Failure
            raise ConnectorReadError(Failure.failed, "404 not found")
        return {"response": {"data": found}}

    monkeypatch.setattr(pull, "connector_read", read)
    add = portal.fake.add
    add("gmail", "conn_1", {"id": "m1", "message_id": "<CAx1@mail.gmail.com>", "thread_id": "t1",
                            "label_ids": ["INBOX", "UNREAD"], "sender": "Dana <dana@acme.example>",
                            "subject": "Prod is down", "payload": {"headers": auth}})
    add("gmail", "conn_1", {"id": "p9", "label_ids": ["SPAM"], "payload": {"headers": auth}})
    add("googlecalendar", "conn_2", {"calendar_id": "primary", "event_id": "e1", "summary": "1:1", "start_time": soon})
    add("googlecalendar", "conn_2", {"calendar_id": "primary", "event_id": "e2", "change_type": "updated",
                                     "updated_at": "2026-12-07T10:05:00.000Z", "updated_fields": {"summary": {}}})
    add("googlecalendar", "conn_2", {"event_id": "e3", "cancelled_at": "2026-12-07T10:09:00.000Z"})
    add("googlecalendar", "conn_2", {"event_id": "e4", "start_time": far})  # outside the window
    add("googlecalendar", "conn_2", {"event_id": "gone"})  # the read fails: left to the pull
    add("slack", "conn_3", {"channel": "D1", "channel_type": "im", "ts": "1765101600.000100", "user": "U1",
                            "text": "can you look?", "team_id": "T1", "bot_id": ""})
    running = frozenset({"gmail@conn_1", "googlecalendar@conn_2", "slack@conn_3"})
    assert push._commit([dict(e) for e in portal.fake.events], running) == 5
    rows = {(c.account, c.item_id): c for c in list_changes(None, limit=100)}
    assert sorted(rows) == [("gmail@conn_1", "m1"), ("googlecalendar@conn_2", "e1:2026-12-07T10:00:01.000Z"),
                            ("googlecalendar@conn_2", "e2:2026-12-07T10:05:00.000Z"),
                            ("googlecalendar@conn_2", "e3:2026-12-07T10:09:00.000Z"),
                            ("slack@conn_3", "D1:1765101600.000100")]
    assert rows[("googlecalendar@conn_2", "e3:2026-12-07T10:09:00.000Z")].kind == "event_cancelled"
    assert rows[("gmail@conn_1", "m1")].summary["thread"] == "t1"
    assert read_events[0] == {"calendar_id": "primary", "event_id": "e1"}
    # The pull reading the same revisions (and a second push) adds nothing.
    pulled = [pull.Change(app="googlecalendar", item_id=pull.item_key(DEFINITIONS["googlecalendar"], e), kind="event",
                          summary={}) for e in events.values()]
    assert commit_tick("googlecalendar@conn_2", pulled[:3], None) == 0
    assert push._commit([dict(e) for e in portal.fake.events[:1]], running) == 0


def test_an_unwatch_the_portal_did_not_confirm_is_retried_until_it_is(portal):
    """Stopping a watch while the Portal fails keeps the request: the Awareness tick (kept alive for
    it) retries until the Portal confirms, then removes itself. A 404 (no event push) counts as done."""
    from awareness.pipeline import TICK_RUNNER, _job, run_tick_job

    _watch()
    portal.fake.enabled = None  # every call answers 503

    real = portal.fake.request

    def flaky(method, url, **kw):
        return _Response(503, {"error": "busy"}) if portal.fake.enabled is None else real(method, url, **kw)

    portal.fake.request = flaky
    stop_watching(WatchAccount.parse("gmail/work"))
    assert push.pending_withdrawals() == ["conn_1"] and portal.fake.watched == {"conn_1"}
    tick = _job(TICK_RUNNER)
    assert tick is not None
    assert run_tick_job(tick, "") == (True, "") and push.pending_withdrawals() == ["conn_1"]
    portal.fake.enabled = True
    assert run_tick_job(tick, "") == (True, "")
    assert push.pending_withdrawals() == [] and portal.fake.watched == set() and _job(TICK_RUNNER) is None


def test_a_tick_settling_the_last_unwatch_never_removes_the_jobs_of_a_watch_turned_on_meanwhile(portal, monkeypatch):
    """The Awareness tick kept for an unconfirmed unwatch settles it and finds nothing watched; a new
    opt-in lands right then (another process). The tick's check and its removal of the shared jobs are
    one step under the consent lock, so the new watch keeps its tick, digest and check-in jobs."""
    import threading

    from awareness.pipeline import TICK_RUNNER, _job, run_tick_job
    from hermes_scope import carry

    _watch()
    real = portal.fake.request
    portal.fake.request = lambda method, url, **kw: (_Response(503, {"error": "busy"}) if method == "DELETE"
                                                     else real(method, url, **kw))
    stop_watching(WatchAccount.parse("gmail/work"))
    assert push.pending_withdrawals() == ["conn_1"]
    portal.fake.request = real
    calls, opted_in = [], threading.Event()
    outstanding = push.outstanding

    def opt_in():
        start_watching(WatchAccount.parse("slack/team@conn_3"))
        opted_in.set()

    def racing_outstanding():
        calls.append(1)
        if len(calls) == 2:  # after the retry settled the unwatch, while the tick decides to retire
            racer = threading.Thread(target=carry(opt_in))
            racer.start()
            opted_in.wait(timeout=2.0)  # unlocked, the opt-in finishes before the jobs are removed
        return outstanding()

    monkeypatch.setattr(push, "outstanding", racing_outstanding)
    assert run_tick_job(_job(TICK_RUNNER), "") == (True, "")
    assert opted_in.wait(timeout=30)
    assert [a.key for a in watched_accounts()] == ["slack@conn_3"] and _job(TICK_RUNNER) is not None


def test_a_watch_saved_before_event_push_existed_is_offered_once_it_does(portal, monkeypatch):
    """The user watched while the Portal had no event push (404): once it has, the next watcher tick
    offers the same account's id (at most once per retry period), and pulling went on meanwhile."""
    portal.fake.enabled = False
    account = WatchAccount.parse("gmail/work@conn_1")
    job, mode = start_watching(account)
    commit_tick(account.key, [], "10")
    assert mode is None
    portal.fake.enabled = True
    assert run_watch_job(job, account.key) == (True, "") and portal.fake.watched == set()  # tried within the hour
    monkeypatch.setattr(push, "_OFF_RETRY", push.timedelta(0))
    from awareness.queue import delete_state
    delete_state("portal_watch_tried:gmail@conn_1")  # its hour has passed
    assert run_watch_job(job, account.key) == (True, "") and portal.fake.watched == {"conn_1"}
    puts = [c for c in portal.fake.calls if c[0] == "PUT"]
    assert run_watch_job(job, account.key) == (True, "") and [c for c in portal.fake.calls if c[0] == "PUT"] == puts


@pytest.mark.parametrize("answer, outcome, pending", [
    (_Response(200, {"connectionId": "conn_1", "connector": "gmail", "watched": False, "triggers": []}), "withdrawn", []),
    (_Response(502, {"error": "watch_cleanup_pending"}), "cleanup_pending", []),
    (_Response(404, {"error": "Not found"}), "withdrawn", []),
    (_Response(503, {"error": "busy"}), "unconfirmed", ["conn_1"]),
])
def test_what_the_portal_answers_an_unwatch_is_what_the_user_is_told(portal, answer, outcome, pending):
    """200: gone. 502 ``watch_cleanup_pending``: consent stopped there, the Portal clears the vendor side
    itself, so Hermes does not retry. 404: push is off, nothing held. Anything else: retried later."""
    _watch()
    portal.fake.request = lambda method, url, **kw: answer
    assert stop_watching(WatchAccount.parse("gmail/work"), report=True) == (True, outcome)
    assert push.pending_withdrawals() == pending


def test_status_reports_what_happened_never_what_was_only_set_up(portal):
    """A watch the Portal accepted is "registered", not realtime, until a change actually arrives by
    push; the last change, how it came and what triage made of it come from the queue itself."""
    from awareness.queue import StateChange, Verdict, set_states
    from awareness.status import status_report

    _watch()
    push.mirror_watch(WatchAccount.parse("gmail/work@conn_1"), True)
    row = next(r for r in status_report().accounts if r.account == "gmail@conn_1")
    assert (row.coverage, row.push, row.last_received, row.last_checked) == ("feed", "registered", "", "")

    commit_tick("gmail@conn_1", [pull.Change(app="gmail", item_id="m0", kind="message", summary={})], "5")
    row = next(r for r in status_report().accounts if r.account == "gmail@conn_1")
    assert row.push == "registered" and row.last_received_via == "pull"

    auth = [{"name": "Authentication-Results", "value": "mx.google.com; dmarc=pass header.from=acme.example"}]
    portal.fake.add("gmail", "conn_1", {"id": "m1", "label_ids": ["INBOX", "UNREAD"], "sender": "Dana <dana@acme.example>",
                                        "subject": "Prod is down", "payload": {"headers": auth}})
    assert push._commit([dict(e) for e in portal.fake.events], frozenset({"gmail@conn_1"})) == 1
    set_states([StateChange("gmail@conn_1", "m1", ChangeState.digest, Verdict.digest, "a routine update")], triaged=True)
    row = next(r for r in status_report().accounts if r.account == "gmail@conn_1")
    assert row.push == "delivering" and row.last_received_via == "push" and row.last_received
    assert (row.last_verdict, row.last_reason) == ("digest", "a routine update")


def test_a_retry_never_drops_the_unwatch_a_concurrent_stop_owes(portal, monkeypatch):
    """Consent removal and the unwatch it owes the Portal change under one lock that the retry reads
    under: a retry running while a stop is saving waits for it, then finds the unwatch owed (and keeps
    it while the Portal fails), never "still watched, nothing to do"."""
    import threading

    from awareness import consent

    _watch()
    real = portal.fake.request
    portal.fake.request = lambda method, url, **kw: (_Response(503, {"error": "busy"}) if method == "DELETE"
                                                     else real(method, url, **kw))
    raced: list[threading.Thread] = []
    set_watching = consent.set_watching

    def saving(account, on):
        changed = set_watching(account, on)
        racer = threading.Thread(target=push.retry_withdrawals)
        racer.start()
        raced.append(racer)  # runs between the saved "no" and the recorded unwatch
        return changed

    monkeypatch.setattr(consent, "set_watching", saving)
    stop_watching(WatchAccount.parse("gmail/work"))
    raced[0].join(20)
    assert push.pending_withdrawals() == ["conn_1"]  # still owed: the Portal never confirmed


def test_watching_again_starts_from_a_fresh_baseline(portal):
    """Stopping retires the account's place in its feed and its read evidence: a new watch never resumes
    where an earlier one left off."""
    from awareness.pull import last_read, note_read

    account = WatchAccount.parse("gmail/work@conn_1")
    _watch()
    note_read(account.key)
    assert read_cursor(account.key) == "10" and last_read(account.key)
    stop_watching(account)
    assert read_cursor(account.key) is None and last_read(account.key) == ""
    start_watching(account)
    assert read_cursor(account.key) is None


def test_a_new_watch_shows_no_evidence_from_the_stopped_one_but_the_days_counts_stay(portal):
    """Stopping keeps the day's events (counts and costs are summed from them) but none of them is
    evidence for a later watch: a re-watched account is "never checked" until it is read again."""
    from awareness.queue import events_since, record_event
    from awareness.status import status_report

    account = WatchAccount.parse("gmail/work@conn_1")
    _watch()
    record_event("tick", account=account.key, items=3, filtered=1)
    row = next(r for r in status_report().accounts if r.account == account.key)
    assert row.last_checked
    stop_watching(account)
    start_watching(account)
    row = next(r for r in status_report().accounts if r.account == account.key)
    assert (row.last_checked, row.last_received) == ("", "")
    assert [e["items"] for e in events_since("2000-01-01T00:00:00+00:00") if e["kind"] == "tick"] == [3]
    record_event("tick", account=account.key, items=0, filtered=0)  # its first read since
    assert next(r for r in status_report().accounts if r.account == account.key).last_checked


def test_a_stop_while_the_watch_request_is_in_flight_still_ends_the_portal_watch(portal):
    """The PUT runs outside the consent lock: a stop landing before its answer finds the intent saved
    and owes the unwatch, and the late answer is reconciled with the consent as it is now, so the Portal
    is never left watching an account the user stopped."""
    real = portal.fake.request
    stopped: list[bool] = []

    def put_after_a_stop(method, url, **kw):
        if method == "PUT" and not stopped:
            stopped.append(stop_watching(WatchAccount.parse("gmail/work")))  # the user's "no" lands first
        return real(method, url, **kw)

    portal.fake.request = put_after_a_stop
    _job, mode = start_watching(WatchAccount.parse("gmail/work@conn_1"))
    assert stopped == [True] and mode is None
    assert portal.fake.watched == set() and push.pending_withdrawals() == [] and watched_accounts() == []
    assert [m for m, _p in portal.fake.calls][-1] == "DELETE"


def test_pushed_events_need_their_watcher_running_and_the_app_on_when_committed(portal, monkeypatch):
    """Any watcher's tick reads every account's events, and the read waits: an account whose watcher
    was paused meanwhile, or whose app was turned off for this agent, takes nothing from it."""
    from cron.jobs import pause_job
    from tools.connectors.gateway import config as gateway_config

    from awareness.consent import set_watching
    from awareness.watch_jobs import ensure_watcher_job, running_watches

    job = _watch()
    slack = WatchAccount.parse("slack/team@conn_3")
    set_watching(slack, True)
    ensure_watcher_job(slack)
    snapshot = running_watches()
    assert snapshot == frozenset({"gmail@conn_1", "slack@conn_3"})
    auth = [{"name": "Authentication-Results", "value": "mx.google.com; dmarc=pass header.from=acme.example"}]
    portal.fake.add("gmail", "conn_1", {"id": "m1", "label_ids": ["INBOX", "UNREAD"], "sender": "Dana <dana@acme.example>",
                                        "subject": "Prod is down", "payload": {"headers": auth}})
    portal.fake.add("slack", "conn_3", {"channel": "D1", "channel_type": "im", "ts": "1765101600.000100",
                                        "user": "U1", "text": "can you look?"})
    pause_job(job["id"])  # while the events read was waiting
    monkeypatch.setattr(gateway_config, "connector_allowed", lambda app: app != "slack")
    assert push._commit([dict(e) for e in portal.fake.events], snapshot) == 0
    assert list_changes(None, limit=100) == []


def test_concurrent_watcher_ticks_poll_the_portal_once_and_never_move_the_cursor_back(portal):
    """Watcher jobs run in parallel: the due check and its claim are one transaction (one poll a minute
    per profile), and the events cursor only moves forward from where its reader started."""
    import threading

    from awareness.queue import advance_cursor, commit_tick as commit

    _watch()
    barrier = threading.Barrier(2)

    def tick():
        barrier.wait()
        push.ingest_events(frozenset({"gmail@conn_1"}), wait=0)

    threads = [threading.Thread(target=tick) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert len([c for c in portal.fake.calls if c[0] == "GET" and "events" in c[1]]) == 1

    commit(push.EVENTS_CURSOR, [], "7")
    assert not advance_cursor(push.EVENTS_CURSOR, "5", "6")  # a slower reader that started at 5
    assert read_cursor(push.EVENTS_CURSOR) == "7"
    assert advance_cursor(push.EVENTS_CURSOR, "7", "8") and read_cursor(push.EVENTS_CURSOR) == "8"


@pytest.mark.parametrize("code, again_by_itself", [
    ("watch_busy", True),  # the Portal is clearing old triggers: offered again after its wait
    ("connection_inactive", False),  # a retired connection: only the user's new watch
    ("watch_conflict", False),  # a foreign trigger on the account
])
def test_a_watch_the_portal_did_not_take_is_never_shown_as_push_and_the_pull_goes_on(portal, monkeypatch, code,
                                                                                    again_by_itself):
    from awareness.status import status_report

    real = portal.fake.request
    answer = {"on": True}

    def put(method, url, **kw):
        if method == "PUT" and answer["on"]:
            return _Response(409, {"error": code, "connector": "gmail"})
        return real(method, url, **kw)

    portal.fake.request = put
    account = WatchAccount.parse("gmail/work@conn_1")
    job, mode = start_watching(account)
    commit_tick(account.key, [], "10")
    assert mode is None and portal.fake.watched == set()
    assert run_watch_job(job, account.key) == (True, "") and "GMAIL_LIST_HISTORY" in portal.pulled  # still pulled
    row = next(r for r in status_report().accounts if r.account == account.key)
    assert row.push == ""  # never "registered"
    answer["on"] = False
    monkeypatch.setattr(push, "_NOT_WATCHED_RETRY", {**push._NOT_WATCHED_RETRY, "watch_busy": push.timedelta(0)})
    from awareness.queue import write_state
    if again_by_itself:
        write_state("portal_watch_tried:gmail@conn_1", push._hermes_now().isoformat())  # its wait has passed
    run_watch_job(job, account.key)
    assert (portal.fake.watched == {"conn_1"}) is again_by_itself
    start_watching(account)  # the user's own new watch always offers it again
    assert portal.fake.watched == {"conn_1"}


def test_watch_answers_are_told_apart_and_busy_waits_only_for_its_retry_after(portal, monkeypatch):
    """Every 409 the watch route gives is told apart by its code, and ``watch_busy``'s Retry-After sets
    when the next watcher tick (never a wake) offers the watch again; a retired connection and a
    foreign trigger wait for the user. The pull goes on throughout."""
    from datetime import datetime

    from awareness.queue import read_state
    from tools.connectors.gateway.errors import IdempotencyConflict, parse_gateway_error

    busy = parse_gateway_error(409, {"error": "watch_busy"}, {"retry-after": "45"})
    assert isinstance(busy, IdempotencyConflict) and busy.code == "watch_busy" and busy.retry_after == 45.0
    assert parse_gateway_error(409, {"error": "connection_inactive"}, {}).code == "connection_inactive"
    assert parse_gateway_error(409, {"error": "watch_conflict"}, None).retry_after is None

    answers = {"code": "watch_busy"}
    real = portal.fake.request

    def put(method, url, **kw):
        if method == "PUT" and answers["code"]:
            response = _Response(409, {"error": answers["code"], "connector": "gmail"})
            response.headers = {"retry-after": "45"} if answers["code"] == "watch_busy" else {}
            return response
        return real(method, url, **kw)

    portal.fake.request = put
    account = WatchAccount.parse("gmail/work@conn_1")
    before = push._hermes_now()
    start_watching(account)
    again = datetime.fromisoformat(read_state("portal_watch_tried:gmail@conn_1")[0])
    assert 44 <= (again - before).total_seconds() <= 60  # its Retry-After, not an hour
    for code in ("connection_inactive", "watch_conflict"):
        answers["code"] = code
        push.mirror_watch(account, True)
        assert read_state("portal_watch_tried:gmail@conn_1")[0] == "never"


def test_a_provider_timeout_is_asked_again_after_its_retry_after_and_owes_a_stop(portal):
    """504 PROVIDER_TIMEOUT with Retry-After (up to 15 min): the watch may have been set up, so a later
    stop still asks the Portal to remove it; the next ask waits for the named time; the pull goes on
    and status never shows push."""
    from datetime import datetime

    from awareness.queue import read_state
    from awareness.status import status_report

    real = portal.fake.request

    def put(method, url, **kw):
        if method == "PUT":
            response = _Response(504, {"error": {"code": "PROVIDER_TIMEOUT", "message": "vendor timed out"}})
            response.headers = {"Retry-After": "900"}
            return response
        return real(method, url, **kw)

    portal.fake.request = put
    account = WatchAccount.parse("gmail/work@conn_1")
    before = push._hermes_now()
    job, mode = start_watching(account)
    assert mode is None
    again = datetime.fromisoformat(read_state("portal_watch_tried:gmail@conn_1")[0])
    assert 895 <= (again - before).total_seconds() <= 960
    commit_tick(account.key, [], "10")
    assert run_watch_job(job, account.key) == (True, "") and "GMAIL_LIST_HISTORY" in portal.pulled
    assert next(r for r in status_report().accounts if r.account == account.key).push == ""
    assert push.mirrored_since(account) is None and read_state("portal_watch:gmail@conn_1")[0] == "unconfirmed"


def test_a_late_watch_answer_after_the_last_stop_is_retried_by_a_job_until_the_portal_settles(portal):
    """The stop's DELETE succeeds before the in-flight PUT lands, the late PUT then watches the account,
    and the unwatch it owes fails: the retry job survives (or is recreated after the stop removed the
    last watch's jobs) and keeps asking, also from a later process reading the stored state, until the
    Portal confirms; then it removes itself."""
    from awareness.pipeline import TICK_RUNNER, _job, run_tick_job
    from cron.jobs import list_jobs

    real = portal.fake.request
    state = {"stopped": False, "deletes_fail": False}

    def put_lands_after_the_stop(method, url, **kw):
        if method == "PUT" and not state["stopped"]:
            state["stopped"] = True
            assert stop_watching(WatchAccount.parse("gmail/work")) is True  # its DELETE succeeds first
            state["deletes_fail"] = True
        if method == "DELETE" and state["deletes_fail"]:
            return _Response(503, {"error": "busy"})
        return real(method, url, **kw)

    portal.fake.request = put_lands_after_the_stop
    start_watching(WatchAccount.parse("gmail/work@conn_1"))
    assert watched_accounts() == [] and portal.fake.watched == {"conn_1"} and push.pending_withdrawals() == ["conn_1"]
    tick = _job(TICK_RUNNER)
    assert tick is not None  # kept by the unsettled request, or recreated by its failed unwatch
    assert run_tick_job(tick, "") == (True, "") and _job(TICK_RUNNER) is not None  # still failing: kept
    state["deletes_fail"] = False
    assert run_tick_job(_job(TICK_RUNNER), "") == (True, "")
    assert portal.fake.watched == set() and not push.outstanding() and _job(TICK_RUNNER) is None


def test_a_watch_request_whose_process_died_is_withdrawn_by_the_retry_job(portal, monkeypatch):
    """The process died with its PUT out (it may have reached the Portal) and the user then stopped: the
    stored in-flight mark keeps the retry job, which owes and sends the unwatch, then removes itself."""
    from awareness.pipeline import TICK_RUNNER, _job, run_tick_job

    real_put = push._put_watch

    def dies_after_sending(account):
        portal.fake.watched.add(account.connection_id)
        raise SystemExit("killed")

    monkeypatch.setattr(push, "_put_watch", dies_after_sending)
    with pytest.raises(SystemExit):
        start_watching(WatchAccount.parse("gmail/work@conn_1"))
    monkeypatch.setattr(push, "_put_watch", real_put)
    stop_watching(WatchAccount.parse("gmail/work"))  # the user's stop, in a later process
    assert push.outstanding() and _job(TICK_RUNNER) is not None  # the unreconciled request keeps the job
    assert run_tick_job(_job(TICK_RUNNER), "") == (True, "")
    assert portal.fake.watched == set() and not push.outstanding() and _job(TICK_RUNNER) is None


def test_a_queued_watch_request_keeps_its_intent_when_the_one_before_it_is_refused(portal, monkeypatch):
    """Two watch requests for one connection: the first is answered 404 while the second waits its
    turn, then the second's process dies with its PUT out. The first's answer never erases the
    second's saved intent, so the user's later stop still ends the Portal watch."""
    import threading
    from contextlib import contextmanager

    from awareness.pipeline import TICK_RUNNER, _job, run_tick_job

    account = WatchAccount.parse("gmail/work@conn_1")
    portal.fake.enabled = False
    start_watching(account)  # consent and jobs; push off for now: nothing held
    portal.fake.enabled = True
    real_put, real_owner = push._put_watch, push._portal_owner
    puts: list[str] = []
    second_waits, first_done = threading.Event(), threading.Event()

    def put(acct):
        puts.append(threading.current_thread().name)
        if len(puts) == 1:  # the first request: push still off at the gateway
            portal.fake.enabled = False
            try:
                return real_put(acct)
            finally:
                portal.fake.enabled = True
        portal.fake.watched.add(acct.connection_id)  # the second reaches the Portal, then its process dies
        raise SystemExit("killed")

    @contextmanager
    def ordered_owner(connection_id):
        name = threading.current_thread().name
        if name == "first":
            assert second_waits.wait(5)  # the second request is queued behind this one
        elif name == "second":
            second_waits.set()
            assert first_done.wait(5)
        try:
            with real_owner(connection_id):
                yield
        finally:
            if name == "first":
                first_done.set()

    monkeypatch.setattr(push, "_put_watch", put)
    monkeypatch.setattr(push, "_portal_owner", ordered_owner)
    racers = [threading.Thread(target=push.mirror_watch, args=(account, True), name=n) for n in ("first", "second")]
    for racer in racers:
        racer.start()
    for racer in racers:
        racer.join(20)
    monkeypatch.setattr(push, "_put_watch", real_put)
    monkeypatch.setattr(push, "_portal_owner", real_owner)
    assert puts == ["first", "second"] and portal.fake.watched == {"conn_1"}
    stop_watching(WatchAccount.parse("gmail/work"))  # the user's stop, in a later process
    if push.outstanding():
        assert _job(TICK_RUNNER) is not None and run_tick_job(_job(TICK_RUNNER), "") == (True, "")
    assert portal.fake.watched == set() and not push.outstanding()


def test_an_app_turned_off_while_a_calendar_event_is_read_drops_its_buffered_push_items(portal, monkeypatch):
    """Shaping the page can take a while (a Calendar delivery reads its event): eligibility is read again
    at the actual commit, so Slack turned off meanwhile keeps none of its already-shaped items."""
    from datetime import timedelta

    from tools.connectors.gateway import config as gateway_config

    from awareness.consent import set_watching
    from awareness.watch_jobs import ensure_watcher_job, running_watches
    from hermes_time import now as hermes_now

    _watch()
    for entry in ("googlecalendar/cal@conn_2", "slack/team@conn_3"):
        set_watching(WatchAccount.parse(entry), True)
        ensure_watcher_job(WatchAccount.parse(entry))
    off: set[str] = set()
    monkeypatch.setattr(gateway_config, "connector_allowed", lambda app: app not in off)
    soon = (hermes_now() + timedelta(days=1)).isoformat()

    def slow_event_read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        off.add("slack")  # the user turns Slack off while this read is out
        return {"response": {"data": {"id": "e1", "updated": "2026-12-07T10:00:01.000Z", "status": "confirmed",
                                      "start": {"dateTime": soon}}}}

    monkeypatch.setattr(pull, "connector_read", slow_event_read)
    portal.fake.add("slack", "conn_3", {"channel": "D1", "channel_type": "im", "ts": "1765101600.000100",
                                        "user": "U1", "text": "can you look?"})
    portal.fake.add("googlecalendar", "conn_2", {"calendar_id": "primary", "event_id": "e1", "start_time": soon})
    assert push._commit([dict(e) for e in portal.fake.events], running_watches()) == 1
    assert [c.account for c in list_changes(None, limit=100)] == ["googlecalendar@conn_2"]


def test_evidence_is_cut_at_the_exact_instant_a_watch_stopped(portal):
    """Stamps a fraction of a millisecond apart are told apart (SQLite's julianday would round them
    together): a tick just before the stop is not evidence for the new watch, one just after is."""
    from datetime import datetime, timedelta

    from awareness import queue

    account = WatchAccount.parse("gmail/work@conn_1")
    _watch()
    stop_watching(account)
    start_watching(account)
    mark = datetime.fromisoformat(queue.read_state("evidence_since:" + account.key)[0])
    with queue.transaction() as conn:
        conn.execute("INSERT INTO awareness_events (at, kind, account) VALUES (?, 'tick', ?)",
                     ((mark - timedelta(microseconds=300)).isoformat(), account.key))
    assert "checked_at" not in queue.latest_evidence().get(account.key, {})
    after = (mark + timedelta(microseconds=300)).isoformat()
    with queue.transaction() as conn:
        conn.execute("INSERT INTO awareness_events (at, kind, account) VALUES (?, 'tick', ?)", (after, account.key))
    assert queue.latest_evidence()[account.key]["checked_at"] == after


def test_a_watch_turned_back_on_while_a_stop_waits_for_the_portal_keeps_its_job_and_state(portal):
    """The stop's DELETE is still out when the user watches the account again: the stop's local cleanup
    runs under the consent lock after the Portal answered and finds the newer choice, so it removes
    neither the job nor the new watch's mirror state or cursor."""
    from awareness.watch_jobs import watcher_job

    from awareness.queue import watch_generation

    account = WatchAccount.parse("gmail/work@conn_1")
    _watch()
    before = watch_generation(account.key)  # a run of the stopped watch began here
    real = portal.fake.request
    rewatched: list = []

    def rewatch_during_delete(method, url, **kw):
        answer = real(method, url, **kw)
        if method == "DELETE" and not rewatched:
            rewatched.append(start_watching(account))  # another caller, while the stop waits
            commit_tick(account.key, [], "42")
        return answer

    portal.fake.request = rewatch_during_delete
    stop_watching(account)
    assert rewatched and [a.key for a in watched_accounts()] == [account.key]
    assert watcher_job(account) is not None and read_cursor(account.key) == "42"
    assert push.mirrored_since(account) is not None and portal.fake.watched == {"conn_1"}
    # The stopped watch ended at the user's "no", though no cleanup ran: its run keeps nothing.
    with pull.current_watch(account.key, before) as current:
        assert not current
    with pull.current_watch(account.key, watch_generation(account.key)) as current:
        assert current


@pytest.mark.parametrize("case", ["legacy beside id", "duplicate labels", "duplicate labels, one watched again"])
def test_a_stop_matching_several_entries_ends_and_cleans_up_each_one_it_removed(portal, portal_rows, case):
    """A plain stop matches by label too, so one "no" can withdraw several entries: each one it removed
    ends its watch (a run begun in it keeps nothing), owes its unwatch and loses its job, cursor and
    mirror; an entry the user watches again while the stop waits for the Portal keeps all of them."""
    from awareness.consent import set_watching
    from awareness.queue import watch_generation
    from awareness.watch_jobs import ensure_watcher_job, watcher_job

    portal_rows.append({"connector": "gmail", "connectionId": "conn_4", "alias": "work"})
    if case == "legacy beside id":
        ids, stop = ["gmail@conn_1"], WatchAccount.parse("gmail@conn_1")
        legacy = WatchAccount.parse("gmail")
    else:
        ids, stop, legacy = ["gmail/work@conn_1", "gmail/work@conn_4"], WatchAccount.parse("gmail/work"), None
    for entry in ids:
        start_watching(WatchAccount.parse(entry))
    if legacy is not None:
        set_watching(legacy, True)
        ensure_watcher_job(legacy)
    entries = [WatchAccount.parse(e) for e in ids] + ([legacy] if legacy else [])
    for entry in entries:
        commit_tick(entry.key, [], "7")
    began = {e.key: watch_generation(e.key) for e in entries}
    again = WatchAccount.parse("gmail/work@conn_4") if case.endswith("watched again") else None
    real = portal.fake.request

    def rewatch_during_delete(method, url, **kw):
        answer = real(method, url, **kw)
        if again is not None and method == "DELETE" and "conn_1" in url:
            start_watching(again)
            commit_tick(again.key, [], "42")
        return answer

    portal.fake.request = rewatch_during_delete
    assert stop_watching(stop, report=True) == (True, push.WITHDRAWN)
    assert [a.key for a in watched_accounts()] == ([again.key] if again else [])
    for entry in entries:
        with pull.current_watch(entry.key, began[entry.key]) as current:
            assert not current  # its watch ended at the "no", watched again or not
        kept = again is not None and entry.key == again.key
        assert (watcher_job(entry) is not None, read_cursor(entry.key), push.mirrored_since(entry) is not None) == (
            (True, "42", True) if kept else (False, None, False))
    assert portal.fake.watched == ({"conn_4"} if again else set())


def test_watching_again_replaces_only_the_gone_connection_never_the_watched_one(portal, portal_rows):
    """Watching an account again retires a reconnected-away grant of the same name, exactly that one:
    the account being watched keeps its cursor and pending rows (a label match would reset them)."""
    from awareness.consent import set_watching
    from awareness.watch_jobs import ensure_watcher_job, watcher_job

    account = WatchAccount.parse("gmail/work@conn_1")
    _watch()
    commit_tick(account.key, [pull.Change(app="gmail", item_id="p1", kind="message", summary={})], None)
    gone = WatchAccount.parse("gmail/work@conn_0")  # retired by a reconnect: not listed active
    set_watching(gone, True)
    ensure_watcher_job(gone)
    start_watching(account)  # watched again, e.g. from another surface
    assert [a.key for a in watched_accounts()] == [account.key] and watcher_job(gone) is None
    assert read_cursor(account.key) == "10" and [c.item_id for c in list_changes(None, limit=100)] == ["p1"]


def test_a_stops_cleanup_spares_nothing_for_a_new_grant_that_only_shares_a_name(portal, portal_rows):
    """A stop removing a bare ``gmail`` beside ``gmail@conn_1`` cleans up both, though the user watched a
    new ``gmail@conn_4`` (whose name a bare grant would match) while the stop waited for the Portal;
    the new grant keeps its own job and state."""
    from awareness.consent import set_watching
    from awareness.watch_jobs import ensure_watcher_job, watcher_job

    portal_rows.append({"connector": "gmail", "connectionId": "conn_4"})
    first, legacy, new = (WatchAccount.parse(e) for e in ("gmail@conn_1", "gmail", "gmail@conn_4"))
    start_watching(first)
    set_watching(legacy, True)
    ensure_watcher_job(legacy)
    for entry in (first, legacy):
        commit_tick(entry.key, [], "7")
    real = portal.fake.request

    def watch_new_during_delete(method, url, **kw):
        answer = real(method, url, **kw)
        if method == "DELETE" and new.key not in {a.key for a in watched_accounts()}:
            start_watching(new)
        return answer

    portal.fake.request = watch_new_during_delete
    stop_watching(first)
    assert [a.key for a in watched_accounts()] == [new.key] and watcher_job(new) is not None
    for entry in (first, legacy):
        assert (watcher_job(entry), read_cursor(entry.key)) == (None, None)


def test_an_older_stops_delete_never_lands_after_a_newer_watchs_put(portal):
    """Requests about one connection go to the Portal one at a time, each re-reading the choice just
    before it is sent. Both orders end with the Portal holding the user's latest choice: a re-watch
    whose PUT is ready while the stop's DELETE is still out waits for it (the PUT lands last), and a
    stop's DELETE that only gets its turn after the re-watch finished is not sent at all."""
    import threading

    from awareness.watch_jobs import watcher_job

    account = WatchAccount.parse("gmail/work@conn_1")
    _watch()
    real = portal.fake.request
    put_tried, rewatches = threading.Event(), []

    def slow_delete(method, url, **kw):
        if method == "PUT" and rewatches:
            put_tried.set()
        if method == "DELETE" and not rewatches:
            racer = threading.Thread(target=lambda: rewatches.append(start_watching(account)))
            rewatches.append(racer)
            racer.start()
            put_tried.wait(timeout=2.0)  # unserialized, the re-watch's PUT lands while this DELETE is out
        return real(method, url, **kw)

    portal.fake.request = slow_delete
    stop_watching(account)
    rewatches[0].join(20)
    assert [a.key for a in watched_accounts()] == [account.key] and watcher_job(account) is not None
    assert portal.fake.watched == {"conn_1"}  # the newer choice is what the Portal holds
    assert [m for m, _p in portal.fake.calls[-2:]] == ["DELETE", "PUT"]

    # The other order: the stop decided (and owes) its DELETE, the re-watch completes, then the DELETE
    # gets its turn: it is no longer owed and never sent.
    from awareness import consent

    with consent.watch_change_lock():
        consent.set_watching(account, False)
        assert push.owe_withdrawal(account)
    start_watching(account)
    sent = len(portal.fake.calls)
    assert push.withdraw_owed(account) == push.WITHDRAWN
    assert portal.fake.calls[sent:] == [] and portal.fake.watched == {"conn_1"}


def test_the_last_outstanding_answer_retires_the_shared_jobs_when_nothing_is_watched(portal):
    """The stop kept the shared jobs for a PUT still out; that PUT's answer comes back, its compensating
    DELETE succeeds at once, and nothing is watched or owed any more: the jobs go then and there, not
    only on a later tick that may never come."""
    from cron.jobs import list_jobs

    real = portal.fake.request
    stopped: list[bool] = []

    def stop_before_the_put_lands(method, url, **kw):
        if method == "PUT" and not stopped:
            stopped.append(stop_watching(WatchAccount.parse("gmail/work")))
            assert [j["name"] for j in list_jobs(include_disabled=True)]  # kept: the PUT is still out
        return real(method, url, **kw)

    portal.fake.request = stop_before_the_put_lands
    start_watching(WatchAccount.parse("gmail/work@conn_1"))
    assert stopped == [True] and portal.fake.watched == set() and not push.outstanding()
    assert list_jobs(include_disabled=True) == []
