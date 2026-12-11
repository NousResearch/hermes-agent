"""Every SQLite page reader reports the same ``positions`` for the same rows.

``get_messages_page(positions=)`` gets each served row's place: the key its page is ordered by. The Desktop orders
rows it holds from separate pages by it, so the newest-segments lineage page and the whole-lineage read, and the
legacy display read and the indexed one, must agree row for row.
"""

import pytest

from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from persistence.sqlite.conversation._store import transcript_paging
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from tests.fixtures.storage_holder import raw_holder
from tests.persistence_sqlite.conversation.test_lineage_latest_page_cost import PAGE, _seed


def _walk_positions(db, tip: str) -> dict[int, int]:
    """Every row's place, read newest page first with the cursor, the way the Desktop pages back."""
    placed: dict[int, int] = {}
    cursor = None
    while True:
        positions: dict[int, int] = {}
        rows, has_more, cursor = get_messages_page(
            db, tip, view=TranscriptView.DISPLAY, limit=PAGE, latest=True, include_ancestors=True,
            before_cursor=cursor, positions=positions)
        assert set(positions) == {row["id"] for row in rows}
        placed.update(positions)
        if not has_more:
            return placed


def test_newest_segments_pages_place_rows_as_the_whole_lineage_read_does(tmp_path, monkeypatch):
    from persistence.sqlite._holder import StoreHolder

    db = StoreHolder(tmp_path / "lineage.db")
    try:
        tip = _seed(db, 40)
        whole: dict[int, int] = {}
        rows, _more, _cursor = get_messages_page(db, tip, view=TranscriptView.DISPLAY, include_ancestors=True,
                                                 positions=whole)
        order = [whole[row["id"]] for row in rows]
        assert order == sorted(order) and len(set(order)) == len(order)
        # The rotated copies are newer rows shown at their ancestors' places.
        assert any(row["id"] != whole[row["id"]] for row in rows)

        assert _walk_positions(db, tip) == whole
        monkeypatch.setattr(transcript_paging, "read_lineage_tail_page", lambda *_args, **_kwargs: None)
        assert _walk_positions(db, tip) == whole
    finally:
        db.close()


@pytest.fixture
def compacted(tmp_path):
    """One session after an in-place compaction that carried its opening ask: a newer row at the oldest place."""
    from persistence_assembly import open_persistence, profile_scope
    from persistence import SessionId
    from persistence.conversation.sessions import NewSession

    store = open_persistence(profile_scope(home=tmp_path))
    sid = "in-place"
    store.sessions.create(NewSession(SessionId(sid), "cli"))
    for i in range(4):
        store.messages.append(sid, NewMessage("user", f"ask {i}", timestamp=100.0 + 2 * i))
        store.messages.append(sid, NewMessage("assistant", f"answer {i}", timestamp=101.0 + 2 * i))
    loaded = store.messages.read_conversation(sid, ConversationRequest(include_row_ids=True))
    head = NewMessage.from_live(loaded[0].as_openai_message())
    tail = [NewMessage.from_live(m.as_openai_message()) for m in loaded[-2:]]
    watermark = store.messages.active_watermark(sid)
    store.messages.compact(sid, [head, NewMessage("user", "[CONTEXT COMPACTION] summary"), *tail],
                           watermark=watermark, carried_tail_count=len(tail))
    yield raw_holder(store), sid
    store.close()


@pytest.mark.parametrize("latest", [False, True])
def test_the_legacy_display_read_places_rows_as_the_indexed_read_does(compacted, monkeypatch, latest):
    db, sid = compacted

    def read():
        positions: dict[int, int] = {}
        rows, _more, _cursor = get_messages_page(db, sid, view=TranscriptView.DISPLAY, limit=6, latest=latest,
                                                 positions=positions)
        return [(row["id"], row["content"], positions[row["id"]]) for row in rows]

    indexed = read()
    if not latest:
        row_id, content, position = indexed[0]
        assert content == "ask 0" and row_id > position, "the carried copy is shown first, at its original's place"
    monkeypatch.setattr(transcript_paging, "_ensure_display_order", lambda *_args, **_kwargs: False)
    assert read() == indexed


def test_a_live_read_places_rows_at_their_ids(compacted):
    db, sid = compacted
    positions: dict[int, int] = {}

    rows, _more, _cursor = get_messages_page(db, sid, view=TranscriptView.ACTIVE, positions=positions)

    assert rows and positions == {row["id"]: row["id"] for row in rows}
