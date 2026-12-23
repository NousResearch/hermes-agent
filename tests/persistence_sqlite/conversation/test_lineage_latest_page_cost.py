"""The newest page of a rotated lineage does not run the whole-lineage read (#164919).

Desktop opens a chat with ``GET /api/sessions/{id}/messages?include_compacted=true&limit=120&order=latest``,
which reads the compression lineage. That read ran the display dedupe over every row of every
segment before keeping one page, so a 34-segment chat took seconds per page and a burst of opens
held the gateway's default executor for minutes. A page is now read from the rows around it, and it
must still be the page the whole-lineage read cuts.
"""

from contextlib import contextmanager

import pytest

from persistence.conversation.messages import TranscriptView
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store import lineage_window, transcript_paging
from persistence.sqlite.conversation._store.messages import append_messages_batch, deactivate_message
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page

SEGMENTS = 6
TIP_ROWS = 40
CARRIED = 3
PAGE = 15


def _seed(db: StoreHolder, ancestor_rows: int, tip_rows: int = TIP_ROWS) -> str:
    """A ``SEGMENTS``-segment rotated lineage: *ancestor_rows* messages per earlier segment, *tip_rows* in the tip."""
    clock = 1_780_000_000.0
    sid = "seg-00"
    create_session(db, sid, source="desktop")
    for seg in range(SEGMENTS):
        rows = []
        for i in range(tip_rows if seg == SEGMENTS - 1 else ancestor_rows):
            clock += 1.0
            rows.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"s{seg} m{i} " + "x" * 300,
                         "timestamp": clock})
        append_messages_batch(db, sid, rows)
        if seg == SEGMENTS - 1:
            return sid
        child = f"seg-{seg + 1:02d}"
        tail = db._read_all("SELECT role, content, timestamp, message_uid FROM messages WHERE session_id = ? "
                            "ORDER BY id DESC LIMIT ?", (sid, CARRIED))
        publish_compression_child(db, parent_session_id=sid, child_session_id=child, source="desktop",
                                  messages=[dict(row) for row in reversed(tail)], require_compression_lease=False)
        sid = child
    return sid


def _page(db: StoreHolder, tip: str, before_cursor=None):
    return get_messages_page(db, tip, view=TranscriptView.DISPLAY, limit=PAGE, latest=True, include_ancestors=True,
                             before_cursor=before_cursor)


def _vm_steps(db: StoreHolder, read) -> int:
    """SQLite VM instructions *read* spends."""
    steps = 0

    def tick() -> int:
        nonlocal steps
        steps += 1
        return 0

    borrow = db._read_ctx

    @contextmanager
    def counted_read(*, reopen: bool = True):
        with borrow(reopen=reopen) as conn:
            conn.set_progress_handler(tick, 1)
            try:
                yield conn
            finally:
                conn.set_progress_handler(None, 0)

    db._read_ctx = counted_read  # type: ignore[method-assign]
    try:
        read()
    finally:
        del db._read_ctx
    return steps


@pytest.fixture
def lineage(tmp_path):
    db = StoreHolder(tmp_path / "long.db")
    try:
        yield db, _seed(db, 400)
    finally:
        db.close()


def test_latest_page_does_not_run_the_whole_lineage_read(lineage):
    db, tip = lineage

    def latest_page():
        rows, has_more, _cursor = _page(db, tip)
        assert len(rows) == PAGE and has_more

    whole = _vm_steps(db, lambda: get_messages_page(db, tip, view=TranscriptView.DISPLAY, include_ancestors=True))
    assert _vm_steps(db, latest_page) < 0.5 * whole


def test_a_page_costs_the_same_however_long_the_segments_are(tmp_path):
    """In-place compaction keeps one segment growing: a two-segment chat with a 29,000-row tip read 520 MB per page."""
    def costs(name: str, rows: int) -> list[int]:
        db = StoreHolder(tmp_path / name)
        try:
            tip = _seed(db, rows, tip_rows=rows)
            _rows, _more, cursor = _page(db, tip)
            return [_vm_steps(db, lambda: _page(db, tip)), _vm_steps(db, lambda: _page(db, tip, cursor)),
                    _vm_steps(db, lambda: get_messages_page(db, tip, view=TranscriptView.DISPLAY, limit=PAGE,
                                                            include_ancestors=True))]
        finally:
            db.close()

    for name, short, long in zip(("latest", "cursor", "oldest"), costs("short.db", 150), costs("long.db", 900)):
        assert long < 1.2 * short, (name, short, long)


def test_a_large_rewind_does_not_widen_the_latest_page_to_the_segment(tmp_path):
    """The rows a rewind removed show nothing, which must not read as "this chat is sparse"."""
    db = StoreHolder(tmp_path / "rewound.db")
    try:
        tip = _seed(db, 40, tip_rows=1500)
        plain = _vm_steps(db, lambda: _page(db, tip))
        db._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET active = 0 WHERE id IN (SELECT id FROM messages WHERE session_id = ? "
            "ORDER BY id DESC LIMIT 120)", (tip,)))
        assert len(_page(db, tip)[0]) == PAGE
        assert _vm_steps(db, lambda: _page(db, tip)) < 8 * plain
    finally:
        db.close()


def _without_uids(conn) -> None:
    conn.execute("UPDATE messages SET message_uid = NULL")


def _every_uid_on_two_rows(conn) -> None:
    """What in-place compaction leaves when it carries every row: the archived row and its live copy."""
    conn.execute("INSERT INTO messages (session_id, role, content, timestamp, message_uid) "
                 "SELECT session_id, role, content, timestamp, message_uid FROM messages ORDER BY id")
    conn.execute("UPDATE messages SET active = 0, compacted = 1 WHERE id <= (SELECT MAX(id) / 2 FROM messages)")


@pytest.mark.parametrize("shape", [_without_uids, _every_uid_on_two_rows])
def test_a_page_the_window_cannot_answer_pays_little_for_asking(tmp_path, monkeypatch, shape):
    """The proof that lets the window answer stops early when it cannot succeed; the wider read then runs as before."""
    monkeypatch.setattr(lineage_window, "_PROOF_ROWS", 40, raising=False)

    def cost_of_asking(rows: int) -> int:
        db = StoreHolder(tmp_path / f"{rows}.db")
        try:
            tip = _seed(db, rows, tip_rows=rows)
            db._execute_write(shape)
            asked = _vm_steps(db, lambda: _page(db, tip))
            with monkeypatch.context() as patch:
                patch.setattr(transcript_paging, "read_lineage_window_page", lambda *_args, **_kwargs: None)
                return asked - _vm_steps(db, lambda: _page(db, tip))
        finally:
            db.close()

    short, long = cost_of_asking(150), cost_of_asking(900)
    assert long < 1.2 * short, (short, long)


def test_cursor_walk_from_the_tip_is_the_whole_lineage_display(lineage):
    db, tip = lineage
    whole, _more, _cursor = get_messages_page(db, tip, view=TranscriptView.DISPLAY, include_ancestors=True)
    assert len(whole) == (SEGMENTS - 1) * 400 + TIP_ROWS
    walked, cursor = [], None
    while True:
        rows, has_more, cursor = _page(db, tip, cursor)
        walked[:0] = rows
        if not has_more:
            break
    assert [(row["id"], row["content"]) for row in walked] == [(row["id"], row["content"]) for row in whole]


def _uid(db: StoreHolder, content: str) -> str:
    return db._read_one("SELECT message_uid FROM messages WHERE content = ?", (content,))[0]


def _carrier_on_a_parent_uid(db: StoreHolder) -> None:
    """A summary carrier holding its parent message's uid, with its own timestamp: it folds onto that row."""
    append_messages_batch(db, "child", [
        {"role": "user", "content": "wrapped", "timestamp": 102.0, "message_uid": _uid(db, "original"),
         "_compressed_summary": True},
        {"role": "assistant", "content": "child3", "timestamp": 103.0}])


def _copies_of_a_rewound_row(db: StoreHolder) -> None:
    """Two copies of a rewound row's uid: both messages take its durable id, and a cursor on the newer one
    stops at the older, which shares a parent timestamp."""
    append_messages_batch(db, "child", [{"role": "user", "content": "rewound", "timestamp": 102.0}])
    uid = _uid(db, "rewound")
    deactivate_message(db, "child", db._read_one("SELECT id FROM messages WHERE content = 'rewound'", ())[0])
    append_messages_batch(db, "child", [
        {"role": "assistant", "content": "older copy", "timestamp": 100.0, "message_uid": uid},
        *({"role": "user", "content": f"between {n}", "timestamp": 103.0 + n} for n in range(3)),
        {"role": "assistant", "content": "newer copy", "timestamp": 106.0, "message_uid": uid},
        {"role": "user", "content": "newest", "timestamp": 107.0}])


def _walk(db: StoreHolder) -> list:
    pages, cursor = [], None
    while True:
        rows, has_more, cursor = get_messages_page(db, "child", view=TranscriptView.DISPLAY, limit=2, latest=True,
                                                   include_ancestors=True, before_cursor=cursor)
        pages.append(([row["content"] for row in rows], has_more, cursor and cursor.encode()))
        if not has_more or len(pages) > 8:  # a cursor that steps back never ends the walk
            return pages


@pytest.mark.parametrize("shape", [_carrier_on_a_parent_uid, _copies_of_a_rewound_row])
def test_a_latest_page_walk_is_the_whole_lineage_reads_walk(tmp_path, monkeypatch, shape):
    """Rows the whole-lineage dedupe links across segments by uid, or by a durable id, not by a timestamp."""
    db = StoreHolder(tmp_path / "lineage.db")
    try:
        create_session(db, "parent", source="desktop")
        append_messages_batch(db, "parent", [{"role": "user", "content": "original", "timestamp": 100.0}])
        publish_compression_child(db, parent_session_id="parent", child_session_id="child", source="desktop",
                                  messages=[{"role": "assistant", "content": "child1", "timestamp": 101.0}],
                                  require_compression_lease=False)
        shape(db)
        walked = _walk(db)
        for bounded_read in ("read_lineage_window_page", "read_lineage_tail_page"):
            monkeypatch.setattr(transcript_paging, bounded_read, lambda *_args, **_kwargs: None)
        assert walked == _walk(db)
    finally:
        db.close()
