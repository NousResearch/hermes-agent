"""Regression for #156992: a compaction summary must sort with its window.

``archive_and_compact`` inserts the summary at write time (``now_ts``) while the
carried tail keeps its original timestamps. Inside the new window the summary is
first by id / display_order and last by timestamp, so timestamp-ordered views
hoist it to the wrong end. These cases drive the production commit entry points on a temp DB.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from agent.compaction.conversation_compression_archive import commit_compaction, coverage_for_commit
from agent.message_metadata import INFLIGHT_TASK_RESTATEMENT
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence.conversation.sessions import NewSession
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session
from tests.persistence_sqlite.conftest import store_for

SID = "sess1"
CHILD = "sess1-child"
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


def _active(db_path: Path, session_id: str = SID) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT id, timestamp, content, message_uid, _compressed_summary, active, compacted "
            "FROM messages WHERE session_id = ? AND active = 1 ORDER BY id",
            (session_id,),
        ).fetchall()]
    finally:
        conn.close()


def _hoisted_summaries(db_path: Path, session_id: str = SID) -> list[int]:
    """The reporter's check: a live summary whose timestamp is after a later-id live row."""
    conn = sqlite3.connect(db_path)
    try:
        return [row[0] for row in conn.execute(
            "SELECT s.id FROM messages s "
            "JOIN messages t ON t.session_id = s.session_id AND t.active = 1 AND t.id > s.id "
            "WHERE s.session_id = ? AND s.active = 1 AND s._compressed_summary = 1 "
            "AND s.timestamp > t.timestamp",
            (session_id,),
        ).fetchall()]
    finally:
        conn.close()


def _assert_id_matches_timestamp_order(rows: list[dict]) -> None:
    by_id = [r["id"] for r in rows]
    by_ts = [r["id"] for r in sorted(rows, key=lambda r: (r["timestamp"], r["id"]))]
    assert by_id == by_ts


def _route_exact_coverage(store) -> str:
    """A gap row (2) the compressor never held is cloned after the summary of rows 1, 3, 4."""
    for i in range(4):
        store.messages.append(SID, NewMessage("user" if i % 2 == 0 else "assistant", f"old turn {i}",
                                              timestamp=BASE_TS + i))
    loaded = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))
    held = [loaded[i].as_openai_message() for i in (0, 2, 3)]
    covered, unresolved = coverage_for_commit(None, SID, held, persistence=store)
    assert covered == [held[0]["_row_id"], held[1]["_row_id"], held[2]["_row_id"]]
    commit_compaction(None, store, SID, [_summary()], covered_ids=covered, unresolved_held=unresolved)
    return SID


def _route_micro_marker(store) -> str:
    """Micro-compaction keeps prefix + marker + suffix at one equal timestamp."""
    for i, content in enumerate(("kept prefix", "summarised a", "summarised b", "kept suffix")):
        store.messages.append(SID, NewMessage("user" if i % 2 == 0 else "assistant", content, timestamp=BASE_TS))
    held = [m.as_openai_message() for m in store.messages.read_conversation(
        SID, ConversationRequest(include_row_ids=True))]
    marker = {"role": "assistant", "content": SUMMARY_TEXT, "_compressed_summary": True}
    commit_compaction(None, store, SID, [held[0], marker, held[3]], carried_messages=[held[0], held[3]])
    return SID


def _route_rotation(store) -> str:
    """Rows appended during the summary call are cloned into the child after its handoff."""
    store.messages.append(SID, NewMessage("user", "old turn 0", timestamp=BASE_TS))
    watermark = store.messages.active_watermark(SID).last_active
    store.messages.append(SID, NewMessage("user", "steer during the summary call", timestamp=BASE_TS + 1))
    store.lineage.publish_compression_child(
        SID, CompressionChild(session_id=CHILD, source="test"), [NewMessage.from_live(_summary())],
        require_compression_lease=False, watermark=watermark)
    return CHILD


@pytest.mark.parametrize("route", [_route_exact_coverage, _route_micro_marker, _route_rotation],
                         ids=["exact_coverage", "micro_marker", "rotation"])
def test_summary_sorts_before_every_later_row_through_production_commit(backend, scope_a, route) -> None:
    """Every commit route (exact coverage, carried micro-marker, rotation) stamps the summary no later
    than any row it writes after it, including rows cloned after the replacement list."""
    store = backend.open(scope_a)
    store.sessions.create(NewSession(SID, "test"))
    session = route(store)

    live = _active(store_for(scope_a), session)
    assert any(r["_compressed_summary"] for r in live)
    _assert_id_matches_timestamp_order(live)
    assert _hoisted_summaries(store_for(scope_a), session) == []


class TestCompactionSummaryTimestamp:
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

        live = _active(db.db_path)
        assert [r["content"] for r in live] == [
            SUMMARY_TEXT, "old turn 2", "old turn 3", "[Current task]\nfinish the job"]
        _assert_id_matches_timestamp_order(live)
        summary, last_tail, replay = live[0], live[2], live[3]
        assert summary["_compressed_summary"] == 1
        assert replay["_compressed_summary"] == 0
        assert replay["timestamp"] >= before
        assert replay["timestamp"] > last_tail["timestamp"]
        assert summary["timestamp"] < live[1]["timestamp"]
