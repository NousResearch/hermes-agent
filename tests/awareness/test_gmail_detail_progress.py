"""A Gmail history record can add more messages than one tick's detail budget, and its messages share
the record's stamp, so the cursor cannot move part way through it. The messages a tick read and
filtered (bulk mail: no row) are remembered with the cursor they were read at, so the next tick reads
on past them instead of the same first 50 again, and the mail after them still arrives."""

from __future__ import annotations

import pytest

from awareness import pull
from awareness.consent import WatchAccount, set_watching
from awareness import queue
from awareness.queue import commit_tick, list_changes, read_cursor, read_state, retire_account
from tools.connectors.read_request import ReadRequest


@pytest.fixture(autouse=True)
def _watched():
    set_watching(WatchAccount.parse("gmail"), True)


def _one_big_record(bulk: int, real: int, then: int = 0):
    """History record 1 adds ``bulk`` promotions then ``real`` personal messages; records 2..1+then add
    one personal message each."""
    details: list[str] = []
    ids = [f"b{n}" for n in range(bulk)] + [f"m{n}" for n in range(real)]

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        args = request.arguments
        if request.tool == "GMAIL_LIST_HISTORY":
            start = int(args["start_history_id"])
            history = ([{"id": "1", "messagesAdded": [{"message": {"id": i}} for i in ids]}] if start < 1 else [])
            history += [{"id": str(n), "messagesAdded": [{"message": {"id": f"x{n}"}}]}
                        for n in range(2, 2 + then) if n > start]
            return {"response": {"data": {"history": history, "historyId": str(1 + then)}}}
        if request.tool == "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID":
            mid = args["message_id"]
            details.append(mid)
            labels = ["INBOX", "CATEGORY_PROMOTIONS"] if mid.startswith("b") else ["INBOX"]
            return {"response": {"data": {"id": mid, "labelIds": labels,
                                          "payload": {"headers": [{"name": "Subject", "value": "hi"}]}}}}
        raise AssertionError(request.tool)

    return read, details


def _queued() -> list[str]:
    return sorted(c.item_id for c in list_changes(None, limit=1000))


def test_mail_after_a_record_of_bulk_bigger_than_the_budget_still_arrives(monkeypatch):
    read, details = _one_big_record(bulk=60, real=5, then=2)
    monkeypatch.setattr(pull, "connector_read", read)
    account = WatchAccount.parse("gmail")
    commit_tick("gmail", [], "0")

    pull.run_watch_tick(account)
    assert len(details) == 50 and _queued() == [] and read_cursor("gmail") == "0"
    pull.run_watch_tick(account)
    # the rest of the record and the records after it: every detail read once, never the first 50 again
    assert sorted(details) == sorted([f"b{n}" for n in range(60)] + [f"m{n}" for n in range(5)] + ["x2", "x3"])
    assert _queued() == sorted([f"m{n}" for n in range(5)] + ["x2", "x3"])
    assert read_cursor("gmail") == "3"
    assert read_state(queue.detail_progress_key("gmail")) is None  # the record is behind the cursor: nothing kept


def test_a_record_needing_several_ticks_still_respects_the_budget(monkeypatch):
    read, details = _one_big_record(bulk=130, real=1)
    monkeypatch.setattr(pull, "connector_read", read)
    account = WatchAccount.parse("gmail")
    commit_tick("gmail", [], "0")
    per_tick = []
    for _ in range(3):
        before = len(details)
        pull.run_watch_tick(account)
        per_tick.append(len(details) - before)
    assert per_tick == [50, 50, 31] and len(set(details)) == len(details)
    assert _queued() == ["m0"] and read_cursor("gmail") == "1"


def test_a_tick_that_fails_to_commit_keeps_no_progress_and_skips_nothing(monkeypatch):
    read, details = _one_big_record(bulk=60, real=1)
    monkeypatch.setattr(pull, "connector_read", read)
    account = WatchAccount.parse("gmail")
    commit_tick("gmail", [], "0")

    def crash(*args, **kwargs):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(pull, "commit_tick", crash)
    with pytest.raises(RuntimeError):
        pull.run_watch_tick(account)
    assert read_state(queue.detail_progress_key("gmail")) is None
    monkeypatch.setattr(pull, "commit_tick", commit_tick)
    details.clear()
    pull.run_watch_tick(account)
    assert details == [f"b{n}" for n in range(50)]  # read again from the start: nothing was kept
    pull.run_watch_tick(account)
    assert _queued() == ["m0"] and read_cursor("gmail") == "1"


def test_progress_belongs_to_its_cursor_and_watch(monkeypatch):
    read, _details = _one_big_record(bulk=60, real=1)
    monkeypatch.setattr(pull, "connector_read", read)
    account = WatchAccount.parse("gmail")
    commit_tick("gmail", [], "0")
    pull.run_watch_tick(account)
    assert read_state(queue.detail_progress_key("gmail")) is not None

    from awareness.queue import rekey_account
    rekey_account("gmail", "gmail@c1")  # the account gets its connection id: its progress moves along
    assert read_state(queue.detail_progress_key("gmail")) is None
    assert read_state(queue.detail_progress_key("gmail@c1")) is not None
    rekey_account("gmail@c1", "gmail")

    retire_account("gmail")  # watching stops: its place in the feed and its progress go
    assert read_state(queue.detail_progress_key("gmail")) is None


def test_progress_saved_at_another_cursor_is_ignored(monkeypatch):
    read, details = _one_big_record(bulk=60, real=1)
    monkeypatch.setattr(pull, "connector_read", read)
    account = WatchAccount.parse("gmail")
    commit_tick("gmail", [], "0")
    pull.run_watch_tick(account)
    commit_tick("gmail", [], "00")  # the cursor moved some other way (same position, other text)
    details.clear()
    pull.run_watch_tick(account)
    assert details == [f"b{n}" for n in range(50)]  # no id is skipped on another cursor's word
