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
def portal(monkeypatch):
    fake = FakePortal()
    client = ConnectorClient(transport=fake, endpoint_resolver=lambda: "https://gateway.test",
                             header_provider=lambda _url: {"Authorization": "Bearer t"})
    monkeypatch.setattr(push, "_client", lambda: client)
    monkeypatch.setattr(accounts, "_portal_accounts",
                        lambda app: [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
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


def test_pushed_mail_without_its_authentication_result_is_left_to_the_pull(portal):
    """The Gmail push shape has no Authentication-Results; the pull, which reads them, queues it."""
    job = _watch()
    portal.fake.add("gmail", "conn_1", {"messageId": "m1", "sender": "Dana <dana@acme.example>",
                                        "subject": "Prod is down", "labelIds": ["INBOX", "UNREAD"]})
    assert run_watch_job(job, "gmail@conn_1") == (True, "")
    rows = {c.item_id: c for c in list_changes(None, limit=100)}
    assert rows["m1"].source.value == "pull" and rows["m1"].summary["subject"] == "pulled"
    assert portal.pulled.count("GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID") == 2


def test_a_paused_watch_takes_no_pushed_events(portal):
    from cron.jobs import pause_job

    job = _watch()
    pause_job(job["id"])
    headers = [{"name": "Authentication-Results", "value": "mx.example; dmarc=pass header.from=b.example"}]
    portal.fake.add("gmail", "conn_1", {"messageId": "m7", "sender": "a@b.example", "subject": "s",
                                        "labelIds": ["INBOX"], "payload": {"headers": headers}})
    from awareness.watch_jobs import _running_watches

    assert _running_watches() == frozenset()
    push.ingest_events(_running_watches(), wait=0)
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
