"""Compaction must not keep a second full copy of the tail it carries forward.

Each compaction inserts the protected tail as fresh rows and flags the originals ``active=0, compacted=0``.
Those originals are neither shown nor searched, so every generation older than the latest pair is dead
weight that grows by one tail per compaction. A body whose text survives nowhere else must stay.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    append_message, archive_and_compact, get_active_message_watermark, get_messages, get_messages_around,
    get_messages_as_conversation, resolve_active_row_id,
)
from persistence.sqlite.conversation._store.search import get_anchored_view, search_messages
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.superseded_bodies import release_superseded_bodies
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from persistence.sqlite.conversation._store.uid_rows import backfill_uid_rows, uid_source

SID = "sess1"
TAIL = "zebrafish tail turn"


def _drop_uid_index(db: StoreHolder) -> None:
    db._execute_write(lambda conn: conn.execute("DROP INDEX idx_messages_session_any_uid"))


@pytest.fixture(params=["uid index", "uid side table"])
def db(tmp_path: Path, request):
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, SID, source="test")
    for i in range(4):
        append_message(handle, SID, role="user" if i % 2 == 0 else "assistant", content=f"old turn {i}")
    append_message(handle, SID, role="user", content=TAIL)
    if request.param == "uid side table":
        _drop_uid_index(handle)
        backfill_uid_rows(handle)
    assert handle._read_retrying_ioerr(uid_source) is not None
    try:
        yield handle
    finally:
        handle.close()


def _query(db: StoreHolder, sql: str, *params) -> list[tuple]:
    conn = sqlite3.connect(db.db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _compact(db: StoreHolder, generation: int, tail_count: int = 1) -> None:
    tail = get_messages_as_conversation(db, SID, include_row_ids=True)[-tail_count:]
    archive_and_compact(db, SID, [{"role": "user", "content": f"summary {generation}"}, *tail],
                        watermark=get_active_message_watermark(db, SID), tail_count=tail_count)


def test_repeated_compactions_keep_at_most_two_bodies_per_carried_message(db: StoreHolder) -> None:
    for generation in range(5):
        _compact(db, generation)

    assert _query(db, "SELECT SUM(active), COUNT(*) FROM messages WHERE content = ?", TAIL) == [(1, 2)]
    assert [m["content"] for m in get_messages(db, SID)][-1] == TAIL
    assert [m["content"] for m in get_messages(db, SID, include_compacted=True)].count(TAIL) == 1
    assert len(search_messages(db, "zebrafish")) == 1


def test_release_waits_for_the_uid_lookup_and_then_catches_up(db: StoreHolder) -> None:
    db._execute_write(lambda conn: conn.execute("DROP TABLE IF EXISTS message_uid_rows"))
    for trigger in ("insert", "update", "delete"):
        db._execute_write(lambda conn, t=trigger: conn.execute(f"DROP TRIGGER IF EXISTS messages_uid_rows_{t}"))
    db._execute_write(lambda conn: conn.execute("DROP INDEX IF EXISTS idx_messages_session_any_uid"))
    for generation in range(3):
        _compact(db, generation)
    assert _query(db, "SELECT COUNT(*) FROM messages WHERE content = ?", TAIL) == [(4,)]

    backfill_uid_rows(db)
    _compact(db, 3)
    assert _query(db, "SELECT COUNT(*) FROM messages WHERE content = ?", TAIL) == [(2,)]


def test_search_context_reads_a_released_neighbour(db: StoreHolder) -> None:
    for generation in range(2):
        _compact(db, generation)

    [match] = search_messages(db, '"old turn 3"')
    assert [m["content"] for m in match["context"]] == ["old turn 2", "old turn 3", TAIL]


@pytest.mark.parametrize("exclude_rewound", [True, False])
def test_bookends_open_on_a_released_message(db: StoreHolder, exclude_rewound: bool) -> None:
    for generation in range(3):
        _compact(db, generation, tail_count=4)
    later = [append_message(db, SID, role="user", content=f"new turn {i}") for i in range(4)]

    view = get_anchored_view(db, SID, later[2], window=1, bookend=3, exclude_rewound=exclude_rewound)
    assert [m["content"] for m in view["bookend_start"]] == ["old turn 0", "old turn 1", "old turn 2"]


def test_released_rows_keep_their_display_anchor(db: StoreHolder) -> None:
    _compact(db, 0)
    _compact(db, 1)

    released = _query(db, "SELECT display_identity, display_order FROM messages WHERE session_id = ? "
                          "AND active = 0 AND compacted = 0 AND content IS NULL", SID)
    live = _query(db, "SELECT display_identity FROM messages WHERE content = ? AND active = 1", TAIL)
    assert len(released) == 1
    assert released[0][0] is not None and released[0][1] is not None
    assert released[0][0] == live[0][0]


def test_a_body_that_no_later_row_repeats_is_kept(db: StoreHolder) -> None:
    _compact(db, 0)
    conn = sqlite3.connect(db.db_path)
    with conn:
        conn.execute("UPDATE messages SET active = 0, compacted = 0 WHERE session_id = ? AND content = 'old turn 1'", (SID,))
    conn.close()

    assert db._execute_write(lambda c: release_superseded_bodies(c, SID)) == 0
    assert _query(db, "SELECT COUNT(*) FROM messages WHERE content = 'old turn 1'") == [(1,)]


def test_a_released_row_still_reads_as_its_message(db: StoreHolder) -> None:
    for generation in range(4):
        _compact(db, generation)
    rows = _query(db, "SELECT id, active, content IS NULL FROM messages WHERE message_uid = "
                      "(SELECT message_uid FROM messages WHERE content = ? LIMIT 1) ORDER BY id", TAIL)
    live = [row_id for row_id, active, _ in rows if active]
    released = [row_id for row_id, _, empty in rows if empty]
    assert len(live) == 1 and len(released) == 3

    raw = {m["id"]: m["content"] for m in get_messages(db, SID, include_inactive=True)}
    page = {m["id"]: m["content"] for m in get_messages_page(
        db, SID, include_inactive=True, include_ancestors=True, tool_preview_chars=100)[0]}
    for row_id in released:
        assert resolve_active_row_id(db, SID, row_id) == live[0]
        assert raw[row_id] == page[row_id] == TAIL
        assert [m["content"] for m in get_messages_around(db, SID, row_id, window=0)["window"]] == [TAIL]
