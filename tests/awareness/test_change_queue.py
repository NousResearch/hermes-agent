"""Behaviour contracts for the awareness change queue: a re-read item is never queued twice, and a
watcher's cursor moves only once the tick's items are committed."""

from __future__ import annotations

import sqlite3

import pytest

from awareness import queue
from awareness.queue import Change, ChangeState, commit_tick, drain_changes, list_changes, read_cursor


def _mail(item_id: str) -> Change:
    return Change(app="gmail", item_id=item_id, kind="email", summary={"subject": f"hello {item_id}"})


def test_insert_is_idempotent_per_account_and_item():
    assert commit_tick("gmail/work", [_mail("m1"), _mail("m2")], "100") == 2
    # The next tick re-reads m2 (overlapping pages) and finds m3.
    assert commit_tick("gmail/work", [_mail("m2"), _mail("m3")], "120") == 1
    # The same item id under another account is its own change.
    assert commit_tick("gmail/home", [_mail("m1")], "7") == 1
    assert sorted((c.account, c.item_id) for c in list_changes()) == [
        ("gmail/home", "m1"), ("gmail/work", "m1"), ("gmail/work", "m2"), ("gmail/work", "m3")]
    drained = drain_changes(limit=10)
    assert len(drained) == 4 and drain_changes(limit=10) == []
    # A drained item seen again is still not news.
    assert commit_tick("gmail/work", [_mail("m1")], "130") == 0
    assert list_changes(ChangeState.new) == []


def test_cursor_advances_only_after_the_items_commit():
    assert commit_tick("slack", [_mail("a")], "1.0") == 1
    # The second insert of the next tick fails (a full disk, a constraint), after the first went in.
    conn = sqlite3.connect(queue._db_path())
    conn.execute("""CREATE TRIGGER fail_on_b BEFORE INSERT ON awareness_changes
                    WHEN NEW.item_id = 'b' BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
    conn.commit()
    conn.close()
    with pytest.raises(sqlite3.DatabaseError):
        commit_tick("slack", [_mail("x"), _mail("b")], "2.0")
    # Neither the cursor nor the half-written tick landed: the next tick reads the same changes again.
    assert read_cursor("slack") == "1.0"
    assert [c.item_id for c in list_changes()] == ["a"]
