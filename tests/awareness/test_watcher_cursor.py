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
