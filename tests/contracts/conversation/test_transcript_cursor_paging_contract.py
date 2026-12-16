"""Dual-backend contract parity for cursor-paged transcript reads (HADESK-354).

Every case runs against both SQLite and the in-memory reference backend through
public ``MessageRepository`` / ``LineageRepository`` operations only.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import (
    NewMessage,
    TranscriptCursor,
    TranscriptRead,
    TranscriptView,
)
from persistence.conversation.sessions import NewSession
from persistence.core.identity import MessageId, SessionId

S1 = SessionId("cursor-contract-s1")
S2 = SessionId("cursor-contract-s2")
S3 = SessionId("cursor-contract-s3")
S4 = SessionId("cursor-contract-s4")
OTHER = SessionId("cursor-contract-other")


def _ts(i: int) -> float:
    return datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC).timestamp() + i


def _seed(backend, scope, session_id: SessionId, count: int, *, prefix: str = "m", start: int = 0):
    store = backend.open(scope)
    store.sessions.create(NewSession(session_id=session_id, source="desktop", model="mock"))
    store.messages.append_batch(
        session_id,
        [
            NewMessage(
                role="user" if (start + i) % 2 == 0 else "assistant",
                content=f"{prefix}-{start + i}",
                timestamp=_ts(start + i),
            )
            for i in range(count)
        ],
    )
    return store


def test_single_segment_display_cursor_walk_and_live_appends(backend, scope_a):
    store = _seed(backend, scope_a, S1, 20, prefix="base")

    p1 = store.messages.read_transcript_page(
        S1, TranscriptRead(view=TranscriptView.DISPLAY, limit=7, latest=True, include_lineage=True),
    )
    assert [r.content for r in p1.rows] == [f"base-{i}" for i in range(13, 20)]
    assert p1.has_more is True
    assert p1.next_cursor is not None

    # Live appends after Page 1 must not shift Page 2.
    store.messages.append_batch(
        S1,
        [NewMessage(role="user", content=f"live-{i}", timestamp=_ts(100 + i)) for i in range(5)],
    )

    p2 = store.messages.read_transcript_page(
        S1,
        TranscriptRead(
            view=TranscriptView.DISPLAY,
            limit=7,
            latest=True,
            before_cursor=TranscriptCursor.decode(p1.next_cursor.encode()),
            include_lineage=True,
        ),
    )
    assert [r.content for r in p2.rows] == [f"base-{i}" for i in range(6, 13)]
    assert p2.has_more is True
    assert p2.next_cursor is not None

    p3 = store.messages.read_transcript_page(
        S1,
        TranscriptRead(
            view=TranscriptView.DISPLAY,
            limit=7,
            latest=True,
            before_cursor=p2.next_cursor,
            include_lineage=True,
        ),
    )
    assert [r.content for r in p3.rows] == [f"base-{i}" for i in range(6)]
    assert p3.has_more is False
    assert p3.next_cursor is None


def test_exact_multiple_of_limit_sets_has_more_false(backend, scope_a):
    store = _seed(backend, scope_a, S1, 10, prefix="exact")

    p1 = store.messages.read_transcript_page(
        S1, TranscriptRead(view=TranscriptView.DISPLAY, limit=5, latest=True, include_lineage=True),
    )
    assert p1.has_more is True
    assert p1.next_cursor is not None

    p2 = store.messages.read_transcript_page(
        S1,
        TranscriptRead(
            view=TranscriptView.DISPLAY, limit=5, latest=True, before_cursor=p1.next_cursor, include_lineage=True,
        ),
    )
    assert [r.content for r in p2.rows] == [f"exact-{i}" for i in range(5)]
    assert p2.has_more is False
    assert p2.next_cursor is None


def test_in_place_compaction_mid_scroll_keeps_cursor_boundary_exact(backend, scope_a):
    """In-place compaction archiving older rows and cloning the carried tail never shifts or duplicates cursor pages."""
    store = _seed(backend, scope_a, S1, 12, prefix="turn")

    p1 = store.messages.read_transcript_page(
        S1, TranscriptRead(view=TranscriptView.DISPLAY, limit=4, latest=True, include_lineage=True),
    )
    assert [r.content for r in p1.rows] == ["turn-8", "turn-9", "turn-10", "turn-11"]
    assert p1.has_more is True
    assert p1.next_cursor is not None

    # Compact in-place: archive 0..7 and carry 8..11 as cloned active rows with higher physical ids.
    tail_rows = store.messages.read_transcript(S1)[-4:]
    replacement = [
        NewMessage(role="user", content="[CONTEXT SUMMARY]\nEarlier summary", compressed_summary=True, timestamp=_ts(50)),
        *[
            NewMessage(role=r.role, content=r.content, timestamp=r.timestamp, message_uid=r.message_uid)
            for r in tail_rows
        ],
    ]
    store.messages.compact(S1, replacement, carried_tail_count=len(tail_rows))

    p2 = store.messages.read_transcript_page(
        S1,
        TranscriptRead(
            view=TranscriptView.DISPLAY, limit=4, latest=True, before_cursor=p1.next_cursor, include_lineage=True,
        ),
    )
    contents = [r.content for r in p2.rows]
    # None of the carried tail (turn-8..turn-11) may be duplicated, and the summary
    # divider sits right before turn-8 in display order.
    for carried in ("turn-8", "turn-9", "turn-10", "turn-11"):
        assert carried not in contents
    assert contents == ["turn-5", "turn-6", "turn-7", "[CONTEXT SUMMARY]\nEarlier summary"]
    assert p2.has_more is True
    assert p2.next_cursor is not None

    # Walking the rest to the start reconstructs the full DISPLAY transcript prefix exactly.
    older_chunks = [contents]
    cursor = p2.next_cursor
    while cursor is not None:
        nxt = store.messages.read_transcript_page(
            S1,
            TranscriptRead(
                view=TranscriptView.DISPLAY, limit=4, latest=True, before_cursor=cursor, include_lineage=True,
            ),
        )
        older_chunks.append([str(r.content) for r in nxt.rows])
        cursor = nxt.next_cursor if nxt.has_more else None
    prefix = [c for chunk in reversed(older_chunks) for c in chunk]
    full_display = [
        str(r.content)
        for r in store.messages.read_transcript(S1, TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True))
    ]
    assert prefix + ["turn-8", "turn-9", "turn-10", "turn-11"] == full_display


def test_live_rotation_from_single_segment_to_multi_segment_mid_scroll(backend, scope_a):
    """A cursor minted on a single segment still walks cleanly after compaction rotates into a child segment."""
    store = _seed(backend, scope_a, S1, 10, prefix="s1")

    p1 = store.messages.read_transcript_page(
        S1, TranscriptRead(view=TranscriptView.DISPLAY, limit=4, latest=True, include_lineage=True),
    )
    assert [r.content for r in p1.rows] == ["s1-6", "s1-7", "s1-8", "s1-9"]
    assert p1.has_more is True
    assert p1.next_cursor is not None

    # Rotate S1 -> S2 carrying s1-8, s1-9 and append new rows to S2.
    carried = store.messages.read_transcript(S1)[-2:]
    store.lineage.publish_compression_child(
        S1,
        CompressionChild(session_id=S2, source="desktop", model="mock"),
        [NewMessage(role=r.role, content=r.content, timestamp=r.timestamp, message_uid=r.message_uid) for r in carried],
        require_compression_lease=False,
    )
    store.messages.append_batch(
        S2,
        [NewMessage(role="user", content=f"s2-{i}", timestamp=_ts(200 + i)) for i in range(4)],
    )

    # Reading from tip S2 with the cursor minted on S1 lands cleanly on s1-2..s1-5.
    p2 = store.messages.read_transcript_page(
        S2,
        TranscriptRead(
            view=TranscriptView.DISPLAY, limit=4, latest=True, before_cursor=p1.next_cursor, include_lineage=True,
        ),
    )
    assert [r.content for r in p2.rows] == ["s1-2", "s1-3", "s1-4", "s1-5"]
    assert p2.has_more is True
    assert p2.next_cursor is not None

    p3 = store.messages.read_transcript_page(
        S2,
        TranscriptRead(
            view=TranscriptView.DISPLAY, limit=4, latest=True, before_cursor=p2.next_cursor, include_lineage=True,
        ),
    )
    assert [r.content for r in p3.rows] == ["s1-0", "s1-1"]
    assert p3.has_more is False
    assert p3.next_cursor is None


def test_three_segment_lineage_cursor_walk_matches_full_display_order_with_mid_scroll_rotation(backend, scope_a):
    """3-segment lineage cursor walk produces exact byte-for-byte display order even across a 4th rotation mid-scroll."""
    store = _seed(backend, scope_a, S1, 6, prefix="seg1")
    for parent, child, prefix, base_ts in (
        (S1, S2, "seg2", 100),
        (S2, S3, "seg3", 200),
    ):
        carried = store.messages.read_transcript(parent)[-2:]
        store.lineage.publish_compression_child(
            parent,
            CompressionChild(session_id=child, source="desktop", model="mock"),
            [NewMessage(role=r.role, content=r.content, timestamp=r.timestamp, message_uid=r.message_uid) for r in carried],
            require_compression_lease=False,
        )
        store.messages.append_batch(
            child,
            [
                NewMessage(role="user" if i % 2 == 0 else "assistant", content=f"{prefix}-{i}", timestamp=_ts(base_ts + i))
                for i in range(5)
            ],
        )

    expected = [
        r.content
        for r in store.messages.read_transcript(S3, TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True))
    ]
    assert len(expected) == 16  # 6 + 5 + 5

    chunks: list[list[str]] = []
    cursor = None
    tip = S3
    rotated = False
    while True:
        page = store.messages.read_transcript_page(
            tip,
            TranscriptRead(
                view=TranscriptView.DISPLAY, limit=4, latest=True, before_cursor=cursor, include_lineage=True,
            ),
        )
        chunks.append([str(r.content) for r in page.rows])
        if not page.has_more:
            assert page.next_cursor is None
            break
        cursor = page.next_cursor
        assert cursor is not None
        if not rotated:
            rotated = True
            carried_tip = store.messages.read_transcript(S3)[-2:]
            store.lineage.publish_compression_child(
                S3,
                CompressionChild(session_id=S4, source="desktop", model="mock"),
                [
                    NewMessage(role=r.role, content=r.content, timestamp=r.timestamp, message_uid=r.message_uid)
                    for r in carried_tip
                ],
                require_compression_lease=False,
            )
            store.messages.append(S4, NewMessage(role="user", content="seg4-live", timestamp=_ts(400)))
            tip = S4

    reconstructed = [c for chunk in reversed(chunks) for c in chunk]
    assert reconstructed == expected
    # Negative limit / offset on multi-segment lineage matches across SQLite and reference backends.
    neg_limit = store.messages.read_transcript(
        S3, TranscriptRead(view=TranscriptView.DISPLAY, limit=-1, offset=0, latest=True, include_lineage=True),
    )
    assert [str(r.content) for r in neg_limit] == expected[1:]
    neg_offset = store.messages.read_transcript(
        S3, TranscriptRead(view=TranscriptView.DISPLAY, limit=3, offset=-1, latest=True, include_lineage=True),
    )
    assert [str(r.content) for r in neg_offset] == expected[:1]


def test_long_session_id_cursor_round_trips_within_token_limit(backend, scope_a):
    """A 450-character session ID encodes a compact cursor (<= 512 chars) that decodes and isolates across IDs."""
    long_a = SessionId("long-session-" + ("a" * 440))
    long_b = SessionId("long-session-" + ("b" * 440))
    store = _seed(backend, scope_a, long_a, 10, prefix="la")
    store.sessions.create(NewSession(session_id=long_b, source="desktop", model="mock"))
    store.messages.append(long_b, NewMessage(role="user", content="lb-0", timestamp=_ts(1)))

    p1 = store.messages.read_transcript_page(
        long_a, TranscriptRead(view=TranscriptView.DISPLAY, limit=4, latest=True, include_lineage=True),
    )
    assert p1.has_more is True and p1.next_cursor is not None
    encoded = p1.next_cursor.encode()
    assert len(encoded) <= 512
    decoded = TranscriptCursor.decode(encoded)

    p2 = store.messages.read_transcript_page(
        long_a,
        TranscriptRead(view=TranscriptView.DISPLAY, limit=4, latest=True, before_cursor=decoded, include_lineage=True),
    )
    assert [r.content for r in p2.rows] == ["la-2", "la-3", "la-4", "la-5"]
    with pytest.raises(ValueError):
        store.messages.read_transcript_page(
            long_b,
            TranscriptRead(view=TranscriptView.DISPLAY, limit=4, latest=True, before_cursor=decoded, include_lineage=True),
        )


def test_deleted_or_rewound_boundary_row_falls_back_cleanly(backend, scope_a):
    """If the cursor's boundary row is deactivated before page 2, cursor paging still lands on the older rows."""
    store = _seed(backend, scope_a, S1, 10, prefix="row")
    p1 = store.messages.read_transcript_page(
        S1, TranscriptRead(view=TranscriptView.DISPLAY, limit=4, latest=True, include_lineage=True),
    )
    assert [r.content for r in p1.rows] == ["row-6", "row-7", "row-8", "row-9"]
    assert p1.next_cursor is not None

    # Deactivate the exact boundary row (row-6).
    assert store.messages.deactivate_message(S1, p1.rows[0].id) is True

    p2 = store.messages.read_transcript_page(
        S1,
        TranscriptRead(
            view=TranscriptView.DISPLAY, limit=4, latest=True, before_cursor=p1.next_cursor, include_lineage=True,
        ),
    )
    assert [r.content for r in p2.rows] == ["row-2", "row-3", "row-4", "row-5"]
    assert p2.has_more is True


def test_active_view_cursor_walk_and_tool_preview_parity(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=S1, source="desktop", model="mock"))
    big_term = json.dumps({"output": "Q" * 6000 + "TAIL_END", "exit_code": 0})
    big_patch = json.dumps({"path": "f.py", "inline_diff": "+" + ("P" * 4000) + "PATCH_END"})
    store.messages.append_batch(
        S1,
        [
            NewMessage(role="user", content="old-prompt", timestamp=_ts(1)),
            NewMessage(
                role="assistant",
                content="",
                timestamp=_ts(2),
                tool_calls=[
                    {"id": "c-t", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"ls"}'}},
                    {"id": "c-p", "type": "function", "function": {"name": "patch", "arguments": '{"path":"f.py"}'}},
                ],
            ),
            NewMessage(role="tool", content=big_term, tool_call_id="c-t", tool_name="terminal", timestamp=_ts(3)),
            NewMessage(role="tool", content=big_patch, tool_call_id="c-p", tool_name="patch", timestamp=_ts(4)),
            NewMessage(role="assistant", content="old-done", timestamp=_ts(5)),
            *[NewMessage(role="user", content=f"new-{i}", timestamp=_ts(10 + i)) for i in range(5)],
        ],
    )

    p1 = store.messages.read_transcript_page(
        S1,
        TranscriptRead(view=TranscriptView.ACTIVE, limit=5, latest=True, tool_preview_chars=2048),
    )
    assert [r.content for r in p1.rows] == [f"new-{i}" for i in range(5)]
    assert p1.has_more is True
    assert p1.next_cursor is not None

    p2 = store.messages.read_transcript_page(
        S1,
        TranscriptRead(
            view=TranscriptView.ACTIVE,
            limit=5,
            latest=True,
            before_cursor=p1.next_cursor,
            tool_preview_chars=2048,
        ),
    )
    assert p2.has_more is False
    assert p2.next_cursor is None
    by_call = {r.tool_call_id: r for r in p2.rows if r.role == "tool"}
    assert by_call["c-t"].content_truncated is True
    assert "TAIL_END" not in str(by_call["c-t"].content)
    assert by_call["c-p"].content_truncated is False
    assert "PATCH_END" in str(by_call["c-p"].content)


def test_cursor_validation_and_cross_session_rejection(backend, scope_a):
    store = _seed(backend, scope_a, S1, 6, prefix="a")
    store.sessions.create(NewSession(session_id=OTHER, source="desktop", model="mock"))
    store.messages.append(OTHER, NewMessage(role="user", content="other-0", timestamp=_ts(1)))

    p1 = store.messages.read_transcript_page(
        S1, TranscriptRead(view=TranscriptView.DISPLAY, limit=3, latest=True, include_lineage=True),
    )
    assert p1.next_cursor is not None
    cursor = p1.next_cursor

    with pytest.raises(ValueError):
        store.messages.read_transcript_page(
            OTHER,
            TranscriptRead(view=TranscriptView.DISPLAY, limit=3, latest=True, before_cursor=cursor, include_lineage=True),
        )
    with pytest.raises(ValueError):
        TranscriptRead(view=TranscriptView.DISPLAY, limit=3, offset=1, latest=True, before_cursor=cursor)
    with pytest.raises(ValueError):
        TranscriptRead(view=TranscriptView.DISPLAY, limit=3, latest=False, before_cursor=cursor)
    with pytest.raises(ValueError):
        TranscriptRead(view=TranscriptView.ACTIVE, limit=3, latest=True, before_cursor=cursor)
    with pytest.raises(ValueError):
        TranscriptRead(view=TranscriptView.ACTIVE, limit=3, latest=True, after_id=MessageId(1), before_cursor=cursor)
    import base64
    import json

    forged_null_tag = base64.urlsafe_b64encode(
        json.dumps(["m1", 5, 5, "display", None], separators=(",", ":")).encode("utf-8")
    ).decode("ascii").rstrip("=")
    for bad in ("", "!!!", "e30", "WyJtMiIsMSwxLCJkaXNwbGF5IiwibnVsbCJd", forged_null_tag, "x" * 600):
        with pytest.raises(ValueError):
            TranscriptCursor.decode(bad)

    zero = store.messages.read_transcript_page(
        S1, TranscriptRead(view=TranscriptView.DISPLAY, limit=0, latest=True, include_lineage=True),
    )
    assert zero.rows == () and zero.has_more is False and zero.next_cursor is None
