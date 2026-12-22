"""A Gmail detail read answered "not found" skips its message only when Gmail's own deletion record
names it (``awareness.pull._deleted_since``). That record is read at most ``_MAX_PAGES`` pages a tick;
a deletion recorded past them (a mailbox that deleted hundreds of messages since the cursor) is
proven over the next ticks from where the record was read to, instead of failing every tick from
the same first pages. Nothing is skipped without the record naming it, the cursor never moves past
an unproven message, and the saved place belongs to its cursor and watch."""

from __future__ import annotations

import json

import pytest

from awareness import pull, queue
from awareness.consent import WatchAccount, set_watching
from awareness.queue import (commit_tick, end_watch_generation, list_changes, read_cursor, read_state,
                             write_state)
from tools.connectors.read_request import ConnectorReadError, Failure, ReadRequest

_NOT_FOUND = ('<HttpError 404 when requesting https://gmail.googleapis.com/gmail/v1/users/me/messages/x returned '
              '"Requested entity was not found.". Details: "[{\'message\': \'Requested entity was not found.\', '
              '\'domain\': \'global\', \'reason\': \'notFound\'}]">')
_PAGE = 100  # the definition's max_results


class _Gmail:
    """History records 1, 2, 3 add a0, x, z (one each). Deletion records 10, 11, ... delete the ids in
    ``deletions`` in that order (filler ids are other mail). ``missing`` answer their detail read with
    Gmail's 404. Paging: ``_PAGE`` records a page, the token is the offset."""

    def __init__(self, deletions: list[str], missing: set[str]):
        self.deletions = deletions
        self.missing = missing
        self.details: list[str] = []
        self.deletion_reads: list[tuple[int, int]] = []  # (start_history_id, offset) per deletion page

    def __call__(self, request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        args = request.arguments
        if request.tool == "GMAIL_LIST_HISTORY":
            start = int(args["start_history_id"])
            offset = int(args.get("page_token") or 0)
            if args["history_types"] == ["messageDeleted"]:
                self.deletion_reads.append((start, offset))
                records = [{"id": str(10 + n), "messagesDeleted": [{"message": {"id": mid}}]}
                           for n, mid in enumerate(self.deletions) if 10 + n > start]
            else:
                records = [{"id": str(n), "messagesAdded": [{"message": {"id": mid}}]}
                           for n, mid in ((1, "a0"), (2, "x"), (3, "z")) if n > start]
            page = records[offset:offset + _PAGE]
            data = {"history": page, "historyId": str(9 + len(self.deletions))}
            if offset + _PAGE < len(records):
                data["nextPageToken"] = str(offset + _PAGE)
            return {"response": {"data": data}}
        if request.tool == "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID":
            mid = args["message_id"]
            self.details.append(mid)
            if mid in self.missing:
                raise ConnectorReadError(Failure.failed, _NOT_FOUND)
            return {"response": {"data": {"id": mid, "labelIds": ["INBOX"],
                                          "payload": {"headers": [{"name": "Subject", "value": "hi"}]}}}}
        raise AssertionError(request.tool)

    def pages_since(self, mark: int) -> int:
        return len(self.deletion_reads) - mark


@pytest.fixture
def gmail():
    set_watching(WatchAccount.parse("gmail"), True)
    commit_tick("gmail", [], "0")
    return WatchAccount.parse("gmail")


def _filler(n: int) -> list[str]:
    return [f"d{i}" for i in range(n)]


def _queued() -> list[str]:
    return sorted(c.item_id for c in list_changes(None, limit=1000))


def _tick(gmail, feed: _Gmail) -> int:
    """One tick; how many deletion-record pages it read (never more than the page budget)."""
    mark = len(feed.deletion_reads)
    pull.run_watch_tick(gmail)
    pages = feed.pages_since(mark)
    assert pages <= pull._MAX_PAGES
    return pages


def test_a_deletion_recorded_past_the_page_budget_is_proven_on_the_next_tick(gmail, monkeypatch):
    feed = _Gmail(_filler(pull._MAX_PAGES * _PAGE) + ["x"], missing={"x"})
    monkeypatch.setattr(pull, "connector_read", feed)

    assert _tick(gmail, feed) == pull._MAX_PAGES  # the record ran out of pages before naming x
    # Nothing skipped: the mail before x is in, x and what follows wait, the cursor stays before x.
    assert _queued() == ["a0"] and read_cursor("gmail") == "1"

    assert _tick(gmail, feed) == 1  # read on from where the record was read to, not from the cursor
    assert feed.deletion_reads[-1] == (9 + pull._MAX_PAGES * _PAGE, 0)
    assert _queued() == ["a0", "z"] and read_cursor("gmail") == str(9 + len(feed.deletions))
    assert read_state(queue.detail_progress_key("gmail")) is None  # proven: nothing left to keep
    assert feed.details.count("x") == 2 and feed.details.count("z") == 1


def test_a_not_found_never_recorded_as_deleted_skips_nothing_however_long_the_record(gmail, monkeypatch):
    """The same 404 for a whole mailbox: the record is read to its end over bounded ticks, never names
    x, and the tick then fails with the cursor before x, every tick after too."""
    feed = _Gmail(_filler(pull._MAX_PAGES * _PAGE * 2 + 30), missing={"x", "z"})
    monkeypatch.setattr(pull, "connector_read", feed)
    assert _tick(gmail, feed) == pull._MAX_PAGES
    assert _tick(gmail, feed) == pull._MAX_PAGES
    for _ in range(2):
        mark = len(feed.deletion_reads)
        with pytest.raises(pull.WatcherBroken):
            pull.run_watch_tick(gmail)
        assert feed.pages_since(mark) == 1  # only the record's end again, never its whole length
    assert _queued() == ["a0"] and read_cursor("gmail") == "1" and "z" not in feed.details


def test_a_deletion_read_before_the_resume_point_is_still_found(gmail, monkeypatch):
    """z's deletion lies in the first pages, x's past them. The tick proving x reads on from the saved
    point, which no longer covers z: z waits a tick and is proven from the cursor, never failed."""
    feed = _Gmail(["z"] + _filler(pull._MAX_PAGES * _PAGE) + ["x"], missing={"x", "z"})
    monkeypatch.setattr(pull, "connector_read", feed)
    _tick(gmail, feed)
    assert _queued() == ["a0"] and read_cursor("gmail") == "1"
    _tick(gmail, feed)  # x proven; z not covered by the resumed read: left for the next tick
    assert read_cursor("gmail") == "2"
    _tick(gmail, feed)
    assert _queued() == ["a0"] and read_cursor("gmail") == str(9 + len(feed.deletions))
    assert read_state(queue.detail_progress_key("gmail")) is None


def test_the_saved_place_belongs_to_its_cursor(gmail, monkeypatch):
    feed = _Gmail(_filler(pull._MAX_PAGES * _PAGE) + ["x"], missing={"x"})
    monkeypatch.setattr(pull, "connector_read", feed)
    _tick(gmail, feed)
    commit_tick("gmail", [], "01")  # the cursor moved some other way (same position, other text)
    mark = len(feed.deletion_reads)
    _tick(gmail, feed)
    assert feed.deletion_reads[mark] == (1, 0)  # read again from the cursor: no word taken from another
    assert read_cursor("gmail") == "01" and _queued() == ["a0"]


def test_the_saved_place_belongs_to_its_watch(gmail, monkeypatch):
    feed = _Gmail(_filler(pull._MAX_PAGES * _PAGE) + ["x"], missing={"x"})
    monkeypatch.setattr(pull, "connector_read", feed)
    _tick(gmail, feed)
    assert read_state(queue.detail_progress_key("gmail")) is not None
    end_watch_generation("gmail")  # a stop and a new watch: the old watch's progress counts for nothing
    mark = len(feed.deletion_reads)
    _tick(gmail, feed)
    assert feed.deletion_reads[mark] == (1, 0) and read_cursor("gmail") == "1" and "z" not in _queued()


def test_a_stop_while_the_record_is_read_keeps_nothing(gmail, monkeypatch):
    feed = _Gmail(_filler(pull._MAX_PAGES * _PAGE) + ["x"], missing={"x"})

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        if request.arguments.get("history_types") == ["messageDeleted"]:
            end_watch_generation("gmail")
        return feed(request, connect_mcp=connect_mcp)

    monkeypatch.setattr(pull, "connector_read", read)
    pull.run_watch_tick(gmail)
    assert read_state(queue.detail_progress_key("gmail")) is None
    assert _queued() == [] and read_cursor("gmail") == "0"


@pytest.mark.parametrize("stored", [
    {"item": "x", "through": "not-a-number"},
    {"item": 7, "through": "509"},
    "garbage",
])
def test_a_malformed_saved_place_reads_from_the_cursor(gmail, monkeypatch, stored):
    feed = _Gmail(_filler(3) + ["x"], missing={"x"})
    monkeypatch.setattr(pull, "connector_read", feed)
    write_state(queue.detail_progress_key("gmail"), json.dumps(
        {"cursor": "0", "generation": queue.watch_generation("gmail"), "done": [], "deletion": stored}))
    _tick(gmail, feed)
    assert feed.deletion_reads[0] == (0, 0)
    assert _queued() == ["a0", "z"] and read_cursor("gmail") == str(9 + len(feed.deletions))
