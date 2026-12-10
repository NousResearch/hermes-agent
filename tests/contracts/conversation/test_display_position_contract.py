"""``TranscriptRow.display_position``: where ``read_transcript_page`` placed each row it served.

A compaction re-saves earlier messages as new rows: an in-place compaction's carried head copy, a rotated
session's copies of its parent's rows. Their ids are newer than rows they are shown before, so a reader that
holds rows from separate pages (the Desktop's transcript window) cannot order them by id. The position is the
key the page is ordered by, the same one a ``before_cursor`` naming the row carries, and it never moves.
"""

from __future__ import annotations

from persistence import SessionId
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession

SID = "display-position-contract"
SUMMARY = NewMessage("user", "[CONTEXT COMPACTION] summary of the earlier turns")


def _page(store, sid: str = SID, **kwargs):
    return store.messages.read_transcript_page(
        SessionId(sid), TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True, **kwargs))


def _seed(store, sid: str = SID, turns: int = 4, *, parent: str | None = None) -> None:
    store.sessions.create(NewSession(SessionId(sid), "cli", parent_session_id=parent))
    for i in range(turns):
        store.messages.append(sid, NewMessage("user", f"ask {i}", timestamp=100.0 + 2 * i))
        store.messages.append(sid, NewMessage("assistant", f"answer {i}", timestamp=101.0 + 2 * i))


def _compact_keeping_the_opening_ask(store) -> None:
    """An in-place compaction whose replacement carries the opening ask, as the compressor's protected head does."""
    loaded = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))
    head = NewMessage.from_live(loaded[0].as_openai_message())
    tail = [NewMessage.from_live(m.as_openai_message()) for m in loaded[-2:]]
    watermark = store.messages.active_watermark(SID)
    store.messages.compact(SID, [head, SUMMARY, *tail], watermark=watermark, carried_tail_count=len(tail))


def test_a_row_no_compaction_rewrote_is_placed_at_its_id(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store)

    rows = _page(store).rows

    assert rows and [row.display_position for row in rows] == [int(row.id) for row in rows]


def test_an_in_place_copy_keeps_the_place_of_the_message_it_stands_for(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store)
    opening = _page(store).rows[0]
    _compact_keeping_the_opening_ask(store)

    rows = _page(store).rows

    shown = [row for row in rows if row.content == "ask 0"]
    assert len(shown) == 1, "the opening ask is shown once"
    (copy,) = shown
    assert int(copy.id) > int(opening.id), "the compaction re-saved it under a newer id"
    assert copy.display_position == int(opening.id) == rows[0].display_position
    assert rows[0] == copy, "it is still the first row shown"
    positions = [row.display_position for row in rows]
    assert positions == sorted(positions) and len(set(positions)) == len(positions)
    assert [int(row.id) for row in rows] != sorted(int(row.id) for row in rows), "ids are not the page order"


def test_a_rotated_copy_keeps_its_ancestors_place(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store, "rotated-parent", turns=2)
    parent_rows = _page(store, "rotated-parent").rows
    store.sessions.end(SessionId("rotated-parent"), "compression")
    store.sessions.create(NewSession(SessionId("rotated-child"), "cli", parent_session_id="rotated-parent"))
    # The continuation re-saves the parent's last exchange (same role, content and timestamp), then goes on.
    for row in parent_rows[-2:]:
        store.messages.append("rotated-child", NewMessage(row.role, row.content, timestamp=row.timestamp))
    store.messages.append("rotated-child", NewMessage("user", "ask after the rotation", timestamp=200.0))

    rows = _page(store, "rotated-child").rows

    assert [row.content for row in rows] == ["ask 0", "answer 0", "ask 1", "answer 1", "ask after the rotation"]
    by_content = {row.content: row for row in rows}
    for original in parent_rows[-2:]:
        copy = by_content[original.content]
        assert str(copy.session_id) == "rotated-child" and int(copy.id) > int(original.id)
        assert copy.display_position == int(original.id)
    positions = [row.display_position for row in rows]
    assert positions == sorted(positions)


def test_a_place_is_the_same_on_every_page_and_matches_the_cursor(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store, turns=6)
    _compact_keeping_the_opening_ask(store)
    whole = {int(row.id): row.display_position for row in _page(store).rows}

    newest = _page(store, limit=3, latest=True)
    older = _page(store, limit=3, latest=True, before_cursor=newest.next_cursor)

    for page in (newest, older):
        assert page.rows
        assert all(row.display_position == whole[int(row.id)] for row in page.rows)
    assert newest.next_cursor is not None
    assert newest.next_cursor.position == newest.rows[0].display_position


def test_the_stored_row_dict_does_not_carry_the_place(backend, scope_a):
    store = backend.open(scope_a)
    _seed(store, turns=1)

    (row, _answer) = _page(store).rows

    assert row.display_position is not None
    # Read metadata, not a column: snapshots, exports and forks built from the row dict stay as they were.
    assert "display_position" not in row.as_wire_row()
