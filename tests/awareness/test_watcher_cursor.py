"""Behaviour contract for watcher cursors: a tick that cannot read everything (more new items than
its detail budget, more pages than its page budget) never moves the cursor past an item it did not
commit, so a backlog arrives over the next ticks with nothing skipped."""

from __future__ import annotations

import pytest

from awareness import pull
from awareness.consent import WatchAccount
from awareness.queue import list_changes, read_cursor
from tools.connectors.read_request import ReadRequest


def _gmail_feed(total: int, page_size: int = 100):
    """A Gmail history feed holding one added inbox message per history id 1..total."""
    details: list[str] = []

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        args = request.arguments
        if request.tool == "GMAIL_LIST_HISTORY":
            start = int(args["start_history_id"])
            offset = int(args.get("page_token") or 0)
            entries = [n for n in range(1, total + 1) if n > start][offset:offset + page_size]
            more = offset + page_size < len([n for n in range(1, total + 1) if n > start])
            return {"response": {"data": {
                "history": [{"id": str(n), "messagesAdded": [{"message": {"id": f"m{n}"}}]} for n in entries],
                "historyId": str(total), **({"nextPageToken": str(offset + page_size)} if more else {})}}}
        if request.tool == "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID":
            details.append(args["message_id"])
            return {"response": {"data": {"id": args["message_id"], "labelIds": ["INBOX"],
                                          "payload": {"headers": [{"name": "Subject", "value": "hi"}]}}}}
        raise AssertionError(request.tool)

    return read, details


@pytest.mark.parametrize("max_pages, page_size, ticks", [
    (5, 100, 3),  # the detail budget (50 new messages a tick) cuts the tick short
    (1, 20, 7),   # the page budget cuts it short
])
def test_a_backlog_arrives_over_ticks_with_nothing_skipped(monkeypatch, max_pages, page_size, ticks):
    read, details = _gmail_feed(130, page_size)
    monkeypatch.setattr(pull, "connector_read", read)
    monkeypatch.setattr(pull, "_MAX_PAGES", max_pages)
    account = WatchAccount.parse("gmail")
    from awareness.queue import commit_tick
    commit_tick("gmail", [], "0")  # a watcher past its bootstrap, cursor at history id 0
    for _ in range(ticks):
        pull.run_watch_tick(account)
        assert int(read_cursor("gmail")) <= max(int(c.item_id[1:]) for c in list_changes(None, limit=1000))
    assert sorted(int(c.item_id[1:]) for c in list_changes(None, limit=1000)) == list(range(1, 131))
    assert len(details) == 130  # each message's detail read once, never again on a re-read
    assert read_cursor("gmail") == "130"


def _slack_feed(total: int, page_size: int = 10):
    """Slack search, newest first: messages with ts 1..total; new ones can arrive and read ones can
    be deleted meanwhile."""
    state: dict = {"total": total, "deleted": set()}

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        assert request.tool == "SLACK_SEARCH_MESSAGES"
        page = int(request.arguments.get("page") or 1)
        newest_first = [n for n in range(state["total"], 0, -1) if n not in state["deleted"]]
        rows = newest_first[(page - 1) * page_size:page * page_size]
        pages = -(-len(newest_first) // page_size)
        return {"response": {"data": {"messages": {
            "matches": [{"ts": f"{n}.000100", "channel": {"id": "D1", "name": "dm", "is_im": True}, "user": "U9",
                         "username": "dana", "text": f"msg {n}", "type": "message"} for n in rows],
            "paging": {"page": page, "pages": pages}}}}}

    return read, state


def _calendar_feed(total: int, page_size: int = 10):
    """Calendar events list: ``total`` updated events in pages; returns the queries it saw."""
    queries: list[dict] = []

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        args = request.arguments
        queries.append(dict(args))
        offset = int(args.get("pageToken") or 0)
        rows = list(range(offset, min(offset + page_size, total)))
        more = offset + page_size < total
        return {"response": {"data": {
            "items": [{"id": f"e{n}", "updated": "2026-12-07T10:00:00Z", "summary": f"Event {n}",
                       "status": "confirmed", "start": {"dateTime": "2026-12-08T10:00:00Z"},
                       "attendees": [{"self": True, "responseStatus": "needsAction"}]} for n in rows],
            **({"nextPageToken": str(offset + page_size)} if more else {})}}}

    return read, queries


def test_a_slack_backlog_bigger_than_a_tick_resumes_and_skips_nothing(monkeypatch):
    from awareness.queue import commit_tick

    read, state = _slack_feed(70)
    monkeypatch.setattr(pull, "connector_read", read)
    monkeypatch.setattr(pull, "_MAX_PAGES", 2)
    account = WatchAccount.parse("slack")
    commit_tick("slack", [], "0")
    pull.run_watch_tick(account)
    state["total"] = 75  # five new messages arrive while the backlog is read
    pull.run_watch_tick(account)
    state["deleted"] |= {70, 69, 68}  # and three it already read are deleted, shifting later pages up
    for _ in range(8):
        pull.run_watch_tick(account)
    seen = sorted(int(float(c.item_id.split(":")[1])) for c in list_changes(None, limit=1000))
    assert seen == list(range(1, 76))
    assert float(read_cursor("slack")) == 75.0001


def test_a_calendar_backlog_resumes_with_its_own_query_and_ends_at_its_start(monkeypatch):
    from datetime import UTC, datetime, timedelta
    from awareness.queue import commit_tick

    read, queries = _calendar_feed(45)  # five pages: three ticks at two pages each
    monkeypatch.setattr(pull, "connector_read", read)
    monkeypatch.setattr(pull, "_MAX_PAGES", 2)
    account = WatchAccount.parse("googlecalendar")
    commit_tick("googlecalendar", [], "2026-12-07T00:00:00+00:00")
    start = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
    for tick in range(2):
        pull.run_watch_tick(account, now=start + timedelta(minutes=5 * tick))
        assert read_cursor("googlecalendar") == "2026-12-07T00:00:00+00:00"  # not past an unread page
    pull.run_watch_tick(account, now=start + timedelta(minutes=10))
    assert sorted(int(c.item_id.split(":")[0][1:]) for c in list_changes(None, limit=1000)) == list(range(45))
    assert {q["timeMin"] for q in queries} == {start.isoformat(timespec="seconds")}  # one query, resumed
    assert read_cursor("googlecalendar") == start.isoformat(timespec="seconds")  # the backlog's own start
