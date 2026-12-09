"""SQLite regressions for read-side healing of pre-existing corrupted databases and authority pass-through (#155151).

Verifies:
- pre-existing corrupted ``state.db`` files with split non-NULL ``display_order`` slots (including without
  ``idx_messages_session_display_uid``) heal cleanly under ``read_only=True`` across indexed display reads,
  ``display_message_count``, timeline, prompt-page, and conversation reads;
- ``read_only=True`` fallback to ``legacy_display`` and unindexed ``timeline`` heals both non-tool ``(0,1)+(1,0)``
  duplicates and compacted tool stubs while keeping the full archived tool original;
- ``_reconcile_display_orders`` folds drifted ``(0,1)`` pairs into the original chronological slot without folding
  ``(0,0)`` rewound rows;
- ``compress_in_transaction`` forwards ``tail_count`` and ``carried_messages`` through ``archive_on_connection``.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.authority._mutation_publish import compress_in_transaction
from persistence.sqlite.authority._runtime_picks import local_snapshot
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.messages import (
    _reconcile_display_orders,
    append_message,
    append_messages_batch,
    display_message_count,
    get_messages,
    get_messages_as_conversation,
    get_resume_conversations,
    set_user_message_content,
)
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.timeline import get_session_messages_around, get_session_timeline

SID = "corrupted-heal"
FULL_TOOL = "FULL TOOL PAYLOAD " * 50
STUB_TOOL = "[read_file] pruned stub"


def _seed_corrupted_db(path: Path) -> None:
    """Create a DB matching field corruption: non-NULL split display_order slots for (0,1)+(1,0) and (0,1)+(0,1)."""
    holder = StoreHolder(path)
    try:
        create_session(holder, SID, source="cli")
        append_messages_batch(holder, SID, [
            {"role": "user", "content": "head ask  ", "timestamp": 100.0},
            {"role": "assistant", "content": "head reply  ", "timestamp": 110.0},
            {"role": "assistant", "content": "", "timestamp": 115.0,
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "content": FULL_TOOL, "timestamp": 116.0, "tool_call_id": "c1", "tool_name": "read_file"},
            {"role": "user", "content": "second ask", "timestamp": 120.0},
            {"role": "assistant", "content": "second reply", "timestamp": 130.0},
        ])
        rows = get_messages(holder, SID)
        uid_u0, uid_a0, uid_tool, uid_u1 = (
            rows[0]["message_uid"], rows[1]["message_uid"], rows[3]["message_uid"], rows[4]["message_uid"],
        )

        # Simulate pre-fix compaction corruption directly in SQLite: archived originals (0,1) at low display_order
        # AND live/archived copies at distinct higher display_order slots with drifted content/timestamps.
        def _corrupt(conn):
            conn.execute("UPDATE messages SET active = 0, compacted = 1 WHERE session_id = ?", (SID,))
            # Older + newer (0,1) archived duplicate of second ask (drifted timestamp)
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, message_uid) "
                "VALUES (?, 'user', 'second ask (archived gen 2)', 125.0, 0, 1, ?)",
                (SID, uid_u1),
            )
            # Live (1,0) copies with trimmed content / drifted timestamps + pruned tool stub
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, message_uid) "
                "VALUES (?, 'user', 'head ask', 200.0, 1, 0, ?)",
                (SID, uid_u0),
            )
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, message_uid) "
                "VALUES (?, 'assistant', 'head reply', 210.0, 1, 0, ?)",
                (SID, uid_a0),
            )
            # Live (1,0) tool copy with BOTH pruned content AND mismatched timestamp (216.0 vs original 116.0,
            # matching pre-fix gateway DBs where dead _carry_parent_timestamps stamped now_ts onto tool copies).
            conn.execute(
                "INSERT INTO messages (session_id, role, content, tool_call_id, tool_name, timestamp, active, compacted, message_uid) "
                "VALUES (?, 'tool', ?, 'c1', 'read_file', 216.0, 1, 0, ?)",
                (SID, STUB_TOOL, uid_tool),
            )
            # Force distinct non-NULL display_order slots and drop the new index to simulate a pre-fix DB on disk.
            conn.execute("UPDATE messages SET display_order = id WHERE session_id = ?", (SID,))
            conn.execute("DROP INDEX IF EXISTS idx_messages_session_display_uid")

        holder._execute_write(_corrupt)
    finally:
        holder.close()


def test_read_only_indexed_reads_heal_preexisting_corrupted_db_without_new_index(tmp_path: Path):
    """A pre-existing corrupted DB opened ``read_only=True`` (without ``idx_messages_session_display_uid``) paints once."""
    path = tmp_path / "state.db"
    _seed_corrupted_db(path)

    reader = StoreHolder(path, read_only=True)
    try:
        shown = get_messages(reader, SID, include_compacted=True)
        uids = [m["message_uid"] for m in shown]
        assert len(uids) == len(set(uids)), f"duplicate message_uids leaked: {uids}"
        assert display_message_count(reader, SID) == len(shown)

        contents = [m["content"] for m in shown]
        assert "head ask" in contents and "head ask  " not in contents
        assert "head reply" in contents and "head reply  " not in contents
        assert "second ask (archived gen 2)" in contents and "second ask" not in contents
        assert FULL_TOOL in contents and STUB_TOOL not in contents

        timeline = get_session_timeline(reader, SID)
        assert [e["preview"] for e in timeline["entries"]] == ["second ask (archived gen 2)", "head ask"]
        around = get_session_messages_around(reader, SID, timeline["entries"][0]["row_id"])
        assert around is not None
        around_uids = [m["message_uid"] for m in around["messages"]]
        assert len(around_uids) == len(set(around_uids))

        convo = get_messages_as_conversation(reader, SID, include_compacted=True)
        assert len([m["message_uid"] for m in convo]) == len({m["message_uid"] for m in convo})
        _model, display = get_resume_conversations(reader, SID)
        assert len([m["message_uid"] for m in display]) == len({m["message_uid"] for m in display})
    finally:
        reader.close()


def test_read_only_legacy_display_and_unindexed_timeline_heal_duplicates(tmp_path: Path):
    """A single NULL ``display_order`` row triggers ``legacy_display`` / unindexed ``timeline`` under ``read_only=True``; both heal."""
    path = tmp_path / "state.db"
    _seed_corrupted_db(path)

    # Trigger NULL display_order on one active user row via set_user_message_content (real S13 trigger).
    writer = StoreHolder(path)
    try:
        live_user = next(m for m in get_messages(writer, SID) if m["role"] == "user")
        set_user_message_content(writer, SID, live_user["id"], "head ask (edited)")
    finally:
        writer.close()

    reader = StoreHolder(path, read_only=True)
    try:
        shown = get_messages(reader, SID, include_compacted=True)
        uids = [m["message_uid"] for m in shown]
        assert len(uids) == len(set(uids)), f"legacy_display leaked duplicate uids: {uids}"
        contents = [m["content"] for m in shown]
        assert "head ask (edited)" in contents and "head ask  " not in contents
        assert "head reply" in contents and "head reply  " not in contents
        assert "second ask (archived gen 2)" in contents and "second ask" not in contents
        assert FULL_TOOL in contents and STUB_TOOL not in contents

        timeline = get_session_timeline(reader, SID)
        assert [e["preview"] for e in timeline["entries"]] == ["second ask (archived gen 2)", "head ask (edited)"]
        around = get_session_messages_around(reader, SID, timeline["entries"][0]["row_id"])
        assert around is not None
        around_contents = [m["content"] for m in around["messages"]]
        assert FULL_TOOL not in around_contents or STUB_TOOL not in around_contents
        assert len([m["message_uid"] for m in around["messages"]]) == len({m["message_uid"] for m in around["messages"]})
    finally:
        reader.close()


def test_reconcile_display_orders_folds_archived_uid_pair_without_folding_rewound_rows(tmp_path: Path):
    """``_reconcile_display_orders`` restores chronological slots for ``(0,1)+(1,0)`` while leaving ``(0,0)`` rewound rows alone."""
    holder = StoreHolder(tmp_path / "state.db")
    try:
        create_session(holder, SID, source="cli")
        append_messages_batch(holder, SID, [
            {"role": "user", "content": "head  ", "timestamp": 100.0},
            {"role": "assistant", "content": "mid", "timestamp": 110.0},
            {"role": "user", "content": "tail", "timestamp": 120.0},
        ])
        rows = get_messages(holder, SID)
        uid_head, uid_tail = rows[0]["message_uid"], rows[2]["message_uid"]

        def _setup(conn):
            conn.execute("UPDATE messages SET active = 0, compacted = 1 WHERE id IN (?, ?)", (rows[0]["id"], rows[1]["id"]))
            conn.execute("UPDATE messages SET active = 0, compacted = 0 WHERE id = ?", (rows[2]["id"],))
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, message_uid) "
                "VALUES (?, 'assistant', 'SUMMARY', 150.0, 1, 0, ?)",
                (SID, "s" * 32),
            )
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, message_uid) "
                "VALUES (?, 'user', 'head', 160.0, 1, 0, ?)",
                (SID, uid_head),
            )
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, message_uid) "
                "VALUES (?, 'user', 'tail', 120.0, 1, 0, ?)",
                (SID, uid_tail),
            )
            _reconcile_display_orders(holder, conn, SID)

        holder._execute_write(_setup)

        shown = get_messages(holder, SID, include_compacted=True)
        # head folds into its (0,1) slot before mid; tail's (0,0) rewound original is NOT folded so tail stays after SUMMARY.
        assert [m["content"] for m in shown] == ["head", "mid", "SUMMARY", "tail"]
    finally:
        holder.close()


def test_display_uid_index_created_and_cursor_seek_keeps_display_page_index(tmp_path: Path):
    """``idx_messages_session_display_uid`` is created on open and cursor paging still seeks ``idx_messages_display_page``."""
    holder = StoreHolder(tmp_path / "state.db")
    try:
        create_session(holder, SID, source="cli")
        for i in range(15):
            append_message(holder, SID, role="user" if i % 2 == 0 else "assistant", content=f"msg-{i}")
        with holder._read_ctx() as conn:
            idx = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_messages_session_display_uid'"
            ).fetchone()
            assert idx is not None
            from persistence.sqlite.conversation._store.compaction_display import display_copy_filter_sql
            from persistence.sqlite.conversation._store.messages_sql import DISPLAY_VISIBLE_SQL

            plan = [
                str(r[-1])
                for r in conn.execute(
                    "EXPLAIN QUERY PLAN SELECT display_order FROM messages "
                    f"WHERE session_id = ? AND (active = 1 OR compacted = 1){DISPLAY_VISIBLE_SQL}"
                    f"{display_copy_filter_sql('messages')} AND display_order < ? "
                    "GROUP BY display_order ORDER BY display_order DESC LIMIT ?",
                    (SID, 10, 5),
                ).fetchall()
            ]
        assert any("idx_messages_display_page" in line and "display_order<" in line for line in plan), plan
    finally:
        holder.close()


def test_compress_in_transaction_forwards_tail_count_and_carried_messages(tmp_path: Path):
    """``compress_in_transaction`` passes ``tail_count`` and ``carried_messages`` to ``archive_on_connection``."""
    from persistence.authority.bindings import local_session_id

    holder = StoreHolder(tmp_path / "state.db")
    try:
        sid = local_session_id("default", "local", "req-1")
        create_session(holder, sid, source="local", model="test/model")
        append_messages_batch(holder, sid, [
            {"role": "user", "content": "old question alpha", "timestamp": 100.0},
            {"role": "assistant", "content": "old answer alpha", "timestamp": 110.0},
            {"role": "user", "content": "recent unique tail prompt", "timestamp": 120.0},
            {"role": "assistant", "content": "recent unique tail reply", "timestamp": 130.0},
        ])
        loaded = get_messages_as_conversation(holder, sid, include_row_ids=True)
        carried_tail = [dict(loaded[2]), dict(loaded[3])]
        receipt = {
            "profile_id": "default",
            "principal_id": "local",
            "request_id": "req-1",
            "session_id": sid,
            "route": f"agent:main:local:dm:{sid}",
            "entry": {"session_id": sid, "session_key": f"agent:main:local:dm:{sid}", "origin": {"profile": "default"}},
            "policy": {"source": "local", "model": "test/model", "cwd": str(tmp_path)},
        }

        def _seed_and_commit(conn):
            conn.execute("INSERT INTO state_meta(key, value) VALUES (?, ?)", (POLICY_PREFIX + sid, json.dumps(receipt)))
            snap = local_snapshot(holder, conn, sid)
            prepared = {
                "snapshot": snap,
                "in_place": True,
                "messages": [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, *carried_tail],
                "tail_count": 2,
                "carried_messages": carried_tail,
                "summary": "summary",
            }
            compress_in_transaction(holder, conn, sid, {}, prepared)

        holder._execute_write(_seed_and_commit)

        with sqlite3.connect(holder.db_path) as conn:
            conn.row_factory = sqlite3.Row
            tail_originals = conn.execute(
                "SELECT active, compacted FROM messages WHERE session_id = ? AND content = 'recent unique tail prompt' ORDER BY id",
                (sid,),
            ).fetchall()
        assert [(r["active"], r["compacted"]) for r in tail_originals] == [(0, 0), (1, 0)]
        # Rewound original is excluded from search recall -> exactly 1 hit, not 2x FTS5 duplicates.
        assert len(search_messages(holder, "recent unique tail prompt")) == 1
    finally:
        holder.close()
