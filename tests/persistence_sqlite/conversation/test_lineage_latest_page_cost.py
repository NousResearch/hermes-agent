"""The newest page of a rotated lineage costs the page, not the lineage (#164919).

Desktop opens a chat with ``GET /api/sessions/{id}/messages?include_compacted=true&limit=120&order=latest``,
which reads the compression lineage. That read ran the display dedupe over every row of every
segment before keeping one page, so a 34-segment chat took seconds per page and a burst of opens
held the gateway's default executor for minutes. The latest page is now read from the newest
segments only, and it must still be the page the whole-lineage read cuts.
"""

from contextlib import contextmanager

import pytest

from persistence.conversation.messages import TranscriptView
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import append_messages_batch
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page

SEGMENTS = 6
TIP_ROWS = 40
CARRIED = 3
PAGE = 15


def _seed(db: StoreHolder, ancestor_rows: int) -> str:
    """A ``SEGMENTS``-segment rotated lineage: *ancestor_rows* messages per earlier segment, ``TIP_ROWS`` in the tip."""
    clock = 1_780_000_000.0
    sid = "seg-00"
    create_session(db, sid, source="desktop")
    for seg in range(SEGMENTS):
        rows = []
        for i in range(TIP_ROWS if seg == SEGMENTS - 1 else ancestor_rows):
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


def _vm_steps(db: StoreHolder, tip: str) -> int:
    """SQLite VM instructions one Desktop-shaped latest-page read spends."""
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
        rows, has_more, _cursor = _page(db, tip)
    finally:
        del db._read_ctx
    assert len(rows) == PAGE and has_more
    return steps


@pytest.fixture
def lineages(tmp_path):
    short, long = StoreHolder(tmp_path / "short.db"), StoreHolder(tmp_path / "long.db")
    try:
        yield (short, _seed(short, 40)), (long, _seed(long, 400))
    finally:
        short.close()
        long.close()


def test_latest_page_cost_does_not_grow_with_the_earlier_segments(lineages):
    (short, short_tip), (long, long_tip) = lineages
    # Ten times the history behind the same tip: the whole-lineage read paid ~10x.
    assert _vm_steps(long, long_tip) < 1.3 * _vm_steps(short, short_tip)


def test_cursor_walk_from_the_tip_is_the_whole_lineage_display(lineages):
    _short, (db, tip) = lineages
    whole, _more, _cursor = get_messages_page(db, tip, view=TranscriptView.DISPLAY, include_ancestors=True)
    assert len(whole) == (SEGMENTS - 1) * 400 + TIP_ROWS
    walked, cursor = [], None
    while True:
        rows, has_more, cursor = _page(db, tip, cursor)
        walked[:0] = rows
        if not has_more:
            break
    assert [(row["id"], row["content"]) for row in walked] == [(row["id"], row["content"]) for row in whole]
