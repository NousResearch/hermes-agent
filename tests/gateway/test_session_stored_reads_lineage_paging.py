"""Equivalence, boundary, and query-plan tests for reverse-segment lineage paging
and indexed ``transcript_tool_calls_before`` lookups behind ``session.transcript``."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from agent.compaction.context_compressor import (
    SUMMARY_PREFIX,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    _build_recovery_footer,
    _build_verbatim_user_section,
)
from gateway.session_stored_reads import _lineage_window, _window, read_page, read_transcript
from persistence.conversation.messages import ConversationMessage, MessageId, PagedMessage
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import stored_reads
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import (
    _resume_lineage_ids,
    append_messages_batch,
    deactivate_message,
)
from persistence.sqlite.conversation._store.sessions import create_session
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder


def _summary_text(body: str, compacted: int = 4) -> str:
    return (
        f"{SUMMARY_PREFIX}\n{body}"
        + _build_verbatim_user_section([{"role": "user", "content": "earlier question"}])
        + _build_recovery_footer("sid", compacted)
    )


def _seed_rotated_lineage(
    holder: StoreHolder,
    *,
    segments: int = 4,
    turns_per_segment: int = 6,
    carried: int = 2,
    with_handoffs: bool = True,
    with_tool_calls: bool = False,
) -> tuple[str, list[str]]:
    """Build a *segments*-segment rotated compression lineage with optional handoffs and tool calls."""
    clock = 1_780_000_000.0
    sid = "seg-00"
    create_session(holder, sid, source="desktop")
    for seg in range(segments):
        batch: list[dict] = []
        for turn in range(turns_per_segment):
            clock += 1.0
            batch.append({
                "role": "user",
                "content": f"s{seg} q{turn}",
                "timestamp": clock,
            })
            if with_tool_calls and turn % 2 == 1:
                call_id = f"call-s{seg}-t{turn}"
                clock += 1.0
                batch.append({
                    "role": "assistant",
                    "content": "",
                    "timestamp": clock,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": f"s{seg}_t{turn}.txt"}),
                        },
                    }],
                })
                clock += 1.0
                batch.append({
                    "role": "tool",
                    "content": f"wrote s{seg}_t{turn}.txt",
                    "tool_name": "write_file",
                    "tool_call_id": call_id,
                    "timestamp": clock,
                })
            clock += 1.0
            batch.append({
                "role": "assistant",
                "content": f"s{seg} a{turn}",
                "timestamp": clock,
            })
        append_messages_batch(holder, sid, batch)
        if seg == segments - 1:
            break
        child = f"seg-{seg + 1:02d}"
        tail = holder._read_all(
            "SELECT role, content, timestamp, message_uid, tool_call_id, tool_name, "
            "tool_calls, tool_call_uid, tool_call_uids FROM messages "
            "WHERE session_id = ? AND active = 1 ORDER BY id DESC LIMIT ?",
            (sid, carried),
        )
        handoff_msgs: list[dict] = []
        if with_handoffs:
            clock += 1.0
            handoff_msgs.append({
                "role": "user",
                "content": _summary_text(f"## Goal\nsegment {seg} handoff", compacted=turns_per_segment * 2),
                "timestamp": clock,
                "_compressed_summary": True,
            })
        for row in reversed(tail):
            carried_msg = {k: row[k] for k in row.keys() if row[k] is not None}
            if "tool_call_uid" in carried_msg:
                carried_msg["_tool_call_uid"] = carried_msg.pop("tool_call_uid")
            if "tool_call_uids" in carried_msg:
                carried_msg["_tool_call_uids"] = json.loads(carried_msg.pop("tool_call_uids"))
            handoff_msgs.append(carried_msg)
        publish_compression_child(
            holder,
            parent_session_id=sid,
            child_session_id=child,
            source="desktop",
            messages=handoff_msgs,
            require_compression_lease=False,
        )
        sid = child
    lineage = _resume_lineage_ids(holder, sid, display=True)
    return sid, lineage


def _walk_read_pages(store, target: str, lineage: list[str], *, order: str, limit: int, profile_home: str) -> list[tuple]:
    """Walk every page of ``read_page`` in *order* and return ``[(rows, next_key, through), ...]``."""
    pages: list[tuple] = []
    after = None
    for _ in range(1000):
        rows, next_key, through = read_page(
            store, target, order, after, limit,
            profile_home=profile_home, lineage=lineage, whole=len(lineage) > 1,
        )
        pages.append((rows, next_key, through))
        if order == "latest":
            if next_key is None:
                return pages
        else:
            if not rows:
                return pages
        after = next_key
    raise AssertionError("pagination walk exceeded safety bound")


def _walk_read_transcript(store, target: str, lineage: list[str], *, order: str, limit: int, profile_home: str) -> list[dict]:
    """Walk every page of ``read_transcript`` end-to-end with cursor decoding."""
    from gateway.session_stored_reads import _decode_cursor

    binding = (target, None, order)
    pages: list[dict] = []
    held = None
    for _ in range(1000):
        reply = read_transcript(
            store, target, lineage, binding, held, limit,
            profile_home=profile_home, inline_images=False,
        )
        pages.append(reply)
        cursor = reply["next_cursor"]
        if order == "latest":
            if cursor is None:
                return pages
        else:
            if not reply["rows"]:
                return pages
        held = _decode_cursor(cursor, binding)
    raise AssertionError("transcript cursor walk exceeded safety bound")


def _vm_steps(holder: StoreHolder, fn) -> int:
    steps = 0

    def tick() -> int:
        nonlocal steps
        steps += 1
        return 0

    borrow = holder._read_ctx

    @contextmanager
    def counted_read(**kwargs):
        with borrow(**kwargs) as conn:
            conn.set_progress_handler(tick, 1)
            try:
                yield conn
            finally:
                conn.set_progress_handler(None, 0)

    holder._read_ctx = counted_read  # type: ignore[method-assign]
    try:
        fn()
    finally:
        del holder._read_ctx
    return steps


def _forbid_nested_reads(monkeypatch, holder: StoreHolder) -> None:
    original, depth = holder._read_ctx, [0]

    @contextmanager
    def guarded(*args, **kwargs):
        assert depth[0] == 0, "a store read opened inside another read"
        depth[0] += 1
        try:
            with original(*args, **kwargs) as conn:
                yield conn
        finally:
            depth[0] -= 1

    monkeypatch.setattr(holder, "_read_ctx", guarded)


def test_single_segment_session_returns_none_and_matches_baseline(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        holder = raw_holder(store)
        create_session(holder, "solo", source="desktop")
        append_messages_batch(holder, "solo", [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}", "timestamp": 100.0 + i}
            for i in range(12)
        ])
        assert stored_reads.lineage_window_generations(
            holder, "solo", ["solo"], latest=True, after=None, count=5,
        ) is None
        fast_latest = _walk_read_pages(store, "solo", ["solo"], order="latest", limit=4, profile_home=str(tmp_path))
        monkeypatch.setattr(store.messages, "lineage_window_generations", lambda *_a, **_kw: None)
        base_latest = _walk_read_pages(store, "solo", ["solo"], order="latest", limit=4, profile_home=str(tmp_path))
        assert fast_latest == base_latest


@pytest.mark.parametrize("limit", [5, 12], ids=["limit-5", "limit-12"])
def test_multi_segment_lineage_pages_match_full_display_generations(tmp_path, monkeypatch, limit):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        holder = raw_holder(store)
        # Each segment holds 90 rows (> max(limit) + _TOOL_RUN = 76) so the newest segment satisfies
        # read_page(order='latest') strictly on the reverse-segment fast path without reading ancestors.
        target, lineage = _seed_rotated_lineage(holder, segments=4, turns_per_segment=45, carried=2, with_handoffs=True)
        assert len(lineage) == 4

        # Fast path must handle the newest tail without invoking full display_generations.
        fast_probe = store.messages.lineage_window_generations(
            target, lineage, latest=True, after=None, count=limit,
        )
        assert fast_probe is not None

        with monkeypatch.context() as mp:
            mp.setattr(
                stored_reads,
                "display_generations",
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("tail page fell back to full display_generations")),
            )
            first_rows, first_key, _ = read_page(
                store, target, "latest", None, limit,
                profile_home=str(tmp_path), lineage=lineage, whole=True,
            )
        assert first_rows and first_key is not None

        # Full cursor walk (latest & oldest) must match the full-lineage oracle byte-for-byte.
        fast_latest = _walk_read_pages(store, target, lineage, order="latest", limit=limit, profile_home=str(tmp_path))
        fast_oldest = _walk_read_pages(store, target, lineage, order="oldest", limit=limit, profile_home=str(tmp_path))

        monkeypatch.setattr(store.messages, "lineage_window_generations", lambda *_a, **_kw: None)
        base_latest = _walk_read_pages(store, target, lineage, order="latest", limit=limit, profile_home=str(tmp_path))
        base_oldest = _walk_read_pages(store, target, lineage, order="oldest", limit=limit, profile_home=str(tmp_path))

        assert fast_latest == base_latest
        assert fast_oldest == base_oldest
        assert stored_reads.lineage_window_generations(
            holder, target, lineage, latest=False, after=None, count=limit,
        ) is None


@pytest.mark.parametrize("limit", [1, 2], ids=["limit-1", "limit-2"])
def test_tiny_limit_pagination_across_segment_boundaries(tmp_path, monkeypatch, limit):
    import gateway.session_stored_reads as stored_mod

    monkeypatch.setattr(stored_mod, "_TOOL_RUN", 0)
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        holder = raw_holder(store)
        target, lineage = _seed_rotated_lineage(holder, segments=4, turns_per_segment=6, carried=2, with_handoffs=True)
        with monkeypatch.context() as mp:
            mp.setattr(
                stored_reads,
                "display_generations",
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("tail page fell back to full display_generations")),
            )
            first_rows, first_key, _ = read_page(
                store, target, "latest", None, limit,
                profile_home=str(tmp_path), lineage=lineage, whole=True,
            )
        assert first_rows and first_key is not None
        fast_latest = _walk_read_pages(store, target, lineage, order="latest", limit=limit, profile_home=str(tmp_path))
        monkeypatch.setattr(store.messages, "lineage_window_generations", lambda *_a, **_kw: None)
        base_latest = _walk_read_pages(store, target, lineage, order="latest", limit=limit, profile_home=str(tmp_path))
        assert fast_latest == base_latest


def test_handoff_carriers_and_duplicate_handoffs_across_rotated_segments(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        holder = raw_holder(store)
        clock = 1_780_100_000.0
        create_session(holder, "h-seg0", source="desktop")
        append_messages_batch(holder, "h-seg0", [
            {"role": "user", "content": "q0", "timestamp": clock + 1},
            {"role": "assistant", "content": "a0", "timestamp": clock + 2},
            {"role": "user", "content": "carried prompt", "timestamp": clock + 3, "message_uid": "u-carry"},
            {"role": "assistant", "content": "carried answer", "timestamp": clock + 4, "message_uid": "a-carry"},
        ])
        carrier_content = (
            f"{_MERGED_PRIOR_CONTEXT_HEADER}\ncarried prompt\n{_MERGED_SUMMARY_DELIMITER}\n"
            f"{SUMMARY_PREFIX}\n## Goal\nfirst handoff\n{_SUMMARY_END_MARKER}"
        )
        publish_compression_child(
            holder,
            parent_session_id="h-seg0",
            child_session_id="h-seg1",
            source="desktop",
            messages=[
                {
                    "role": "user",
                    "content": carrier_content,
                    "timestamp": clock + 3,
                    "message_uid": "u-carry",
                    "_compressed_summary": True,
                },
                {"role": "assistant", "content": "carried answer", "timestamp": clock + 4, "message_uid": "a-carry"},
                {"role": "user", "content": "seg1 q1", "timestamp": clock + 10},
                {"role": "assistant", "content": "seg1 a1", "timestamp": clock + 11},
            ],
            require_compression_lease=False,
        )
        # Rotate again, unwrapping the carrier while introducing a fresh second handoff plus trailing turns.
        seg2_rows = [
            {"role": "user", "content": _summary_text("## Goal\nsecond handoff", 6), "timestamp": clock + 20, "_compressed_summary": True},
            {"role": "user", "content": "carried prompt", "timestamp": clock + 3, "message_uid": "u-carry"},
            {"role": "assistant", "content": "carried answer", "timestamp": clock + 4, "message_uid": "a-carry"},
        ]
        for i in range(10):
            seg2_rows.append({"role": "user", "content": f"tip q{i}", "timestamp": clock + 30 + i * 2})
            seg2_rows.append({"role": "assistant", "content": f"tip a{i}", "timestamp": clock + 31 + i * 2})
        publish_compression_child(
            holder,
            parent_session_id="h-seg1",
            child_session_id="h-seg2",
            source="desktop",
            messages=seg2_rows,
            require_compression_lease=False,
        )
        lineage = _resume_lineage_ids(holder, "h-seg2", display=True)
        assert lineage == ["h-seg0", "h-seg1", "h-seg2"]

        # Verify any_handoff_at_or_below detects the earlier segment's carrier by uid and misses unrelated uids.
        seg1_max = holder._read_one("SELECT MAX(id) FROM messages WHERE session_id = 'h-seg1'", ())[0]
        assert stored_reads.any_handoff_at_or_below(holder, lineage, seg1_max, [("u-carry", carrier_content)]) is True
        assert stored_reads.any_handoff_at_or_below(holder, lineage, seg1_max, [("no-such-uid", "x")]) is False
        assert stored_reads.any_handoff_at_or_below(holder, lineage, 0, [("u-carry", carrier_content)]) is False
        assert stored_reads.any_handoff_at_or_below(holder, [], seg1_max, [("u-carry", carrier_content)]) is False

        for limit in (1, 2, 4):
            fast_pages = _walk_read_transcript(
                store, "h-seg2", lineage, order="latest", limit=limit, profile_home=str(tmp_path),
            )
            with monkeypatch.context() as mp:
                mp.setattr(store.messages, "lineage_window_generations", lambda *_a, **_kw: None)
                base_pages = _walk_read_transcript(
                    store, "h-seg2", lineage, order="latest", limit=limit, profile_home=str(tmp_path),
                )
            assert fast_pages == base_pages
            compactions = [
                row["text"]
                for page in reversed(fast_pages)
                for row in page["rows"]
                if row["row_kind"] == "compaction"
            ]
            assert compactions == ["## Goal\nfirst handoff", "## Goal\nsecond handoff"]


def test_any_handoff_at_or_below_matches_legacy_uidless_and_unindexed_handoffs(tmp_path):
    holder = StoreHolder(tmp_path / "uidless.db")
    try:
        create_session(holder, "legacy-seg", source="desktop")
        handoff_text = f"{SUMMARY_PREFIX}\n## Goal\nlegacy uidless"
        row_id = holder._execute_write(
            lambda conn: conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, _compressed_summary, active, message_uid) "
                "VALUES (?, 'user', ?, 100.0, 1, 1, '')",
                ("legacy-seg", handoff_text),
            ).lastrowid
        )
        uid_row_id = holder._execute_write(
            lambda conn: conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, _compressed_summary, active, message_uid) "
                "VALUES (?, 'user', ?, 101.0, 1, 1, 'legacy-uid')",
                ("legacy-seg", handoff_text),
            ).lastrowid
        )
        assert stored_reads.any_handoff_at_or_below(holder, ["legacy-seg"], row_id, [(None, handoff_text)]) is True
        assert stored_reads.any_handoff_at_or_below(holder, ["legacy-seg"], row_id - 1, [(None, handoff_text)]) is False
        assert stored_reads.any_handoff_at_or_below(holder, ["legacy-seg"], row_id, [(None, "other text")]) is False

        # Drop the uid index so the per-segment fallback branch is verified too.
        holder._execute_write(lambda conn: conn.execute("DROP INDEX IF EXISTS idx_messages_session_any_uid"))
        assert stored_reads.any_handoff_at_or_below(holder, ["legacy-seg"], uid_row_id, [("legacy-uid", handoff_text)]) is True
        assert stored_reads.any_handoff_at_or_below(holder, ["legacy-seg"], uid_row_id - 1, [("legacy-uid", handoff_text)]) is False
    finally:
        holder.close()


def test_lineage_window_edge_cases_rewound_cursor_duplicate_durable_and_replayed_user(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        holder = raw_holder(store)
        target, lineage = _seed_rotated_lineage(holder, segments=3, turns_per_segment=5, carried=2, with_handoffs=True)

        # Empty / invalid limits and out-of-range cursors safely return None.
        assert stored_reads.lineage_window_generations(holder, target, lineage, latest=True, after=None, count=0) is None
        assert stored_reads.lineage_window_generations(holder, target, lineage, latest=True, after=None, count=-3) is None
        assert stored_reads.lineage_window_generations(holder, target, lineage, latest=True, after=(0, 0), count=5) is None
        assert stored_reads.lineage_window_generations(holder, target, lineage, latest=True, after=(0, 2**63), count=5) is None

        # Duplicate durable_id via a rewound row's uid + consecutive duplicate user text at tip.
        append_messages_batch(holder, target, [{"role": "user", "content": "to-rewind", "timestamp": 1_780_010_000.0}])
        rewound_row = holder._read_one("SELECT id, message_uid FROM messages WHERE content = 'to-rewind'", ())
        deactivate_message(holder, target, int(rewound_row["id"]))
        uid = rewound_row["message_uid"]
        append_messages_batch(holder, target, [
            {"role": "assistant", "content": "dup-copy-1", "timestamp": 1_780_010_010.0, "message_uid": uid},
            {"role": "user", "content": "repeated ask", "timestamp": 1_780_010_011.0},
            {"role": "user", "content": "repeated ask", "timestamp": 1_780_010_012.0},
            {"role": "assistant", "content": "dup-copy-2", "timestamp": 1_780_010_013.0, "message_uid": uid},
            {"role": "user", "content": "final q", "timestamp": 1_780_010_014.0},
            {"role": "assistant", "content": "final a", "timestamp": 1_780_010_015.0},
        ])

        # Verify no nested reads happen during full walk on the fast path.
        _forbid_nested_reads(monkeypatch, holder)
        fast_pages = _walk_read_pages(store, target, lineage, order="latest", limit=2, profile_home=str(tmp_path))

        # Test inclusive 3-tuple cursor and deleted/nonexistent cursor ids directly against baseline.
        all_gens = store.messages.display_generations(target, lineage)
        sample_durable = int(all_gens[-3].durable_id)
        test_afters = [
            None,
            (sample_durable, sample_durable),
            (sample_durable, sample_durable, 1),
            (int(rewound_row["id"]), int(rewound_row["id"])),
            (999_999_999, 999_999_999),
        ]
        fast_windows = [
            _lineage_window(store, target, True, after, 3, lineage)[:4]
            for after in test_afters
        ]

        monkeypatch.setattr(store.messages, "lineage_window_generations", lambda *_a, **_kw: None)
        base_pages = _walk_read_pages(store, target, lineage, order="latest", limit=2, profile_home=str(tmp_path))
        base_windows = [
            _lineage_window(store, target, True, after, 3, lineage)[:4]
            for after in test_afters
        ]

        assert fast_pages == base_pages
        assert fast_windows == base_windows


def test_lineage_window_falls_back_cleanly_for_custom_store_without_fast_methods():
    """A mock/custom store lacking ``lineage_window_generations`` and ``any_handoff_at_or_below`` stays working."""
    paged = tuple(
        PagedMessage(
            message=ConversationMessage.from_openai_message({
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"m{i}",
                "_row_id": i + 1,
            }),
            position=i + 1,
            durable_id=MessageId(i + 1),
        )
        for i in range(6)
    )
    minimal_messages = SimpleNamespace(
        display_generations=lambda _target, _lineage: paged,
        transcript_handoff_rows=lambda _ids, _segs: {},
    )
    minimal_store = SimpleNamespace(messages=minimal_messages)
    rows, keys, more, edge, segs, earlier = _window(
        minimal_store, "seg1", True, None, 2, ["seg0", "seg1"], whole=True,
    )
    assert [row["content"] for row in rows] == ["m4", "m5"]
    assert keys == [(5, 5), (6, 6)]
    assert more is True
    assert edge == (5, 5)
    assert segs == ["seg0", "seg1"]
    assert earlier([]) == set()


def test_reverse_segment_fast_path_skips_scanning_older_compacted_segments(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        holder = raw_holder(store)
        clock = 1_780_000_000.0
        sid = "cost-00"
        create_session(holder, sid, source="desktop")
        for seg in range(6):
            row_count = 100 if seg == 5 else 350
            rows = [
                {
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"s{seg} m{i} " + "x" * 200,
                    "timestamp": clock + i,
                }
                for i in range(row_count)
            ]
            clock += row_count + 10
            append_messages_batch(holder, sid, rows)
            if seg == 5:
                break
            child = f"cost-{seg + 1:02d}"
            tail = holder._read_all(
                "SELECT role, content, timestamp, message_uid FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 2",
                (sid,),
            )
            publish_compression_child(
                holder,
                parent_session_id=sid,
                child_session_id=child,
                source="desktop",
                messages=[dict(r) for r in reversed(tail)],
                require_compression_lease=False,
            )
            sid = child
        target = sid
        lineage = _resume_lineage_ids(holder, target, display=True)
        assert len(lineage) == 6

        fast_result: list = []
        fast_steps = _vm_steps(
            holder,
            lambda: fast_result.append(
                read_page(store, target, "latest", None, 10, profile_home=str(tmp_path), lineage=lineage, whole=True)
            ),
        )

        monkeypatch.setattr(store.messages, "lineage_window_generations", lambda *_a, **_kw: None)
        base_result: list = []
        full_steps = _vm_steps(
            holder,
            lambda: base_result.append(
                read_page(store, target, "latest", None, 10, profile_home=str(tmp_path), lineage=lineage, whole=True)
            ),
        )

        assert fast_result == base_result
        assert fast_steps < 0.5 * full_steps, (fast_steps, full_steps)


def _traced_tool_calls_before(path, monkeypatch, segments: list[str], before_id: int, limit: int):
    statements: list[str] = []
    real_connect = sqlite3.connect

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    holder = StoreHolder(path)
    statements.clear()
    result = stored_reads.transcript_tool_calls_before(holder, segments, before_id, limit=limit)
    holder.close()
    monkeypatch.undo()
    return result, statements


@pytest.mark.parametrize("analyze", [False, True], ids=["no-stats", "analyzed"])
@pytest.mark.parametrize("multi_segment", [False, True], ids=["single-segment", "multi-segment"])
def test_transcript_tool_calls_before_uses_no_temp_btree_sort(tmp_path, monkeypatch, analyze, multi_segment):
    path = tmp_path / "tool_calls_plan.db"
    holder = StoreHolder(path)
    target, lineage = _seed_rotated_lineage(
        holder, segments=4 if multi_segment else 1, turns_per_segment=8, carried=2,
        with_handoffs=False, with_tool_calls=True,
    )
    # Seed unrelated background sessions so an analyzed planner is tested against table-wide noise.
    for other in range(5):
        other_sid = f"other-{other}"
        create_session(holder, other_sid, source="desktop")
        append_messages_batch(holder, other_sid, [
            {"role": "assistant", "content": f"noise {i}", "timestamp": 1_780_200_000.0 + i}
            for i in range(40)
        ])
    max_id = holder._read_one("SELECT MAX(id) FROM messages", ())[0] + 1
    holder.close()

    if analyze:
        raw = sqlite3.connect(path)
        raw.execute("ANALYZE")
        raw.commit()
        raw.close()

    segments = lineage if multi_segment else [target]
    result, statements = _traced_tool_calls_before(path, monkeypatch, segments, max_id, limit=4)
    assert len(result) == 4

    selects = [sql for sql in statements if sql.lstrip().upper().startswith("SELECT")]
    assert selects, statements

    plan_conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        plans = {sql: [row[3] for row in plan_conn.execute("EXPLAIN QUERY PLAN " + sql)] for sql in selects}
    finally:
        plan_conn.close()

    temp_sorts = {sql: plan for sql, plan in plans.items() if any("TEMP B-TREE" in step for step in plan)}
    assert not temp_sorts, temp_sorts
    for sql, plan in plans.items():
        assert any("idx_messages_assistant_calls_by_session" in step for step in plan), (sql, plan)


def test_transcript_tool_calls_before_equivalence_across_segments_and_cursors(tmp_path):
    holder = StoreHolder(tmp_path / "tool_calls_equiv.db")
    try:
        target, lineage = _seed_rotated_lineage(
            holder, segments=4, turns_per_segment=6, carried=2, with_handoffs=False, with_tool_calls=True,
        )
        # Add an unrelated session and also append a late tool-calling row to an older segment
        # so interleaved row ids across segments are exercised too.
        create_session(holder, "unrelated", source="desktop")
        append_messages_batch(holder, "unrelated", [{
            "role": "assistant",
            "content": "",
            "timestamp": 1_780_500_000.0,
            "tool_calls": [{"id": "unrelated-call", "type": "function", "function": {"name": "shell", "arguments": "{}"}}],
        }])
        holder._execute_write(lambda conn: conn.execute(
            "INSERT INTO messages (session_id, role, content, tool_calls, tool_call_uids, timestamp, active) "
            "VALUES (?, 'assistant', '', ?, ?, 1780500005.0, 1)",
            (lineage[0], json.dumps([{"id": "interleaved-old-seg"}]), json.dumps({"interleaved-old-seg": "u-inter"})),
        ))

        all_ids = [int(r[0]) for r in holder._read_all(
            "SELECT id FROM messages WHERE session_id IN ({}) ORDER BY id".format(",".join("?" for _ in lineage)),
            tuple(lineage),
        )]
        cursors = [0, all_ids[0], all_ids[len(all_ids) // 3], all_ids[2 * len(all_ids) // 3], all_ids[-1], all_ids[-1] + 100]
        segment_variants = [
            [],
            [target],
            lineage,
            list(reversed(lineage)),
            [lineage[1], lineage[3], lineage[1], lineage[0]],
        ]

        def reference(segs: list[str], before_id: int, limit: int) -> list[tuple]:
            if limit <= 0 or not segs:
                return []
            with holder._read_ctx() as conn:
                return [tuple(row) for row in conn.execute(
                    "SELECT tool_calls, tool_call_uids FROM messages "
                    "WHERE session_id IN (SELECT value FROM json_each(?)) "
                    "AND role = 'assistant' AND tool_calls IS NOT NULL AND id < ? "
                    "ORDER BY id DESC LIMIT ?",
                    (json.dumps(segs), int(before_id), int(limit)),
                ).fetchall()]

        for segs in segment_variants:
            for before_id in cursors:
                for lim in (0, -2, 1, 2, 5, 16, 50):
                    actual = stored_reads.transcript_tool_calls_before(holder, segs, before_id, limit=lim)
                    expected = reference(segs, before_id, lim)
                    assert actual == expected, (segs, before_id, lim)
    finally:
        holder.close()


def test_read_transcript_end_to_end_rotated_lineage_with_split_tool_calls(tmp_path, monkeypatch):
    import gateway.session_stored_reads as stored_mod

    # Disable tool-run slack so tool results land across page boundaries and invoke _call_context -> transcript_tool_calls_before.
    monkeypatch.setattr(stored_mod, "_TOOL_RUN", 0)
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        holder = raw_holder(store)
        target, lineage = _seed_rotated_lineage(
            holder, segments=3, turns_per_segment=6, carried=2, with_handoffs=True, with_tool_calls=True,
        )
        fast_pages = _walk_read_transcript(
            store, target, lineage, order="latest", limit=3, profile_home=str(tmp_path),
        )
        monkeypatch.setattr(store.messages, "lineage_window_generations", lambda *_a, **_kw: None)
        base_pages = _walk_read_transcript(
            store, target, lineage, order="latest", limit=3, profile_home=str(tmp_path),
        )
        assert fast_pages == base_pages
        tool_rows = [
            row
            for page in reversed(fast_pages)
            for row in page["rows"]
            if row.get("role") == "tool"
        ]
        assert tool_rows and all(row.get("name") == "write_file" and isinstance(row.get("args"), dict) for row in tool_rows)
