"""Regression for #156992: a compaction summary must sort with its window.

``archive_and_compact`` inserts the summary at write time (``now_ts``) while the
carried tail keeps its original timestamps. Inside the new window the summary is
first by id / display_order and last by timestamp, so timestamp-ordered views
hoist it to the wrong end. These cases drive the real backend on a temp DB.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from agent.message_metadata import INFLIGHT_TASK_RESTATEMENT
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session

SID = "sess1"
BASE_TS = 1_700_000_000.0
SUMMARY_TEXT = "[CONTEXT COMPACTION] summary of the earlier turns"


def _summary(content: str = SUMMARY_TEXT) -> dict:
    """Production summaries set ``_compressed_summary`` and carry no timestamp."""
    return {"role": "user", "content": content, "_compressed_summary": True}


@pytest.fixture
def db(tmp_path: Path):
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, SID, source="test")
    try:
        yield handle
    finally:
        handle.close()


def _seed(db: StoreHolder, n: int = 4) -> list[dict]:
    for i in range(n):
        append_message(
            db, SID,
            role="user" if i % 2 == 0 else "assistant",
            content=f"old turn {i}",
            timestamp=BASE_TS + i,
        )
    return get_messages_as_conversation(db, SID, include_row_ids=True)


def _active(db: StoreHolder) -> list[dict]:
    conn = sqlite3.connect(db.db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT id, timestamp, content, message_uid, _compressed_summary, active, compacted "
            "FROM messages WHERE session_id = ? AND active = 1 ORDER BY id",
            (SID,),
        ).fetchall()]
    finally:
        conn.close()


def _hoisted_summaries(db: StoreHolder) -> list[int]:
    """The reporter's check: a live summary whose timestamp is after a later-id live row."""
    conn = sqlite3.connect(db.db_path)
    try:
        return [row[0] for row in conn.execute(
            "SELECT s.id FROM messages s "
            "JOIN messages t ON t.session_id = s.session_id AND t.active = 1 AND t.id > s.id "
            "WHERE s.session_id = ? AND s.active = 1 AND s._compressed_summary = 1 "
            "AND s.timestamp > t.timestamp",
            (SID,),
        ).fetchall()]
    finally:
        conn.close()


def _assert_id_matches_timestamp_order(rows: list[dict]) -> None:
    by_id = [r["id"] for r in rows]
    by_ts = [r["id"] for r in sorted(rows, key=lambda r: (r["timestamp"], r["id"]))]
    assert by_id == by_ts


class TestCompactionSummaryTimestamp:
    def test_micro_marker_stays_between_equal_timestamp_prefix_and_suffix(self, db: StoreHolder) -> None:
        """Micro-compaction keeps prefix + marker + suffix; a marker stamped below an equal-timestamp
        prefix would sort above it, so the retained row before the marker floors the stamp."""
        for i, content in enumerate(("kept prefix", "summarised a", "summarised b", "kept suffix")):
            append_message(db, SID, role="user" if i % 2 == 0 else "assistant", content=content,
                           timestamp=BASE_TS)
        held = get_messages_as_conversation(db, SID, include_row_ids=True)
        marker = {"role": "assistant", "content": SUMMARY_TEXT, "_compressed_summary": True}
        compacted = [held[0], marker, held[3]]

        archive_and_compact(db, SID, compacted, carried_messages=[held[0], held[3]])

        live = _active(db)
        assert [r["content"] for r in live] == ["kept prefix", SUMMARY_TEXT, "kept suffix"]
        _assert_id_matches_timestamp_order(live)
        assert _hoisted_summaries(db) == []

    def test_restated_inflight_turn_still_gets_compaction_time(self, db: StoreHolder) -> None:
        """#121064: a standalone restatement is new at the compaction boundary (not a summary)."""
        seeded = _seed(db)
        tail = [{k: m[k] for k in ("role", "content", "timestamp", "message_uid") if k in m}
                for m in seeded[-2:]]
        restated = {
            "role": "user",
            "content": "[Current task]\nfinish the job",
            "display_metadata": {INFLIGHT_TASK_RESTATEMENT: True},
        }
        before = time.time()
        archive_and_compact(db, SID, [_summary(), *tail, restated], tail_count=2)

        live = _active(db)
        assert [r["content"] for r in live] == [
            SUMMARY_TEXT, "old turn 2", "old turn 3", "[Current task]\nfinish the job"]
        _assert_id_matches_timestamp_order(live)
        summary, last_tail, replay = live[0], live[2], live[3]
        assert summary["_compressed_summary"] == 1
        assert replay["_compressed_summary"] == 0
        assert replay["timestamp"] >= before
        assert replay["timestamp"] > last_tail["timestamp"]
        assert summary["timestamp"] < live[1]["timestamp"]
