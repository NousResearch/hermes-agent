"""A compaction summary sorts with its window: no live summary is stamped after a live row written after it.

Ported from legacy's ``tests/persistence_sqlite/conversation_store/test_compaction_summary_timestamp.py`` (main
80e6519d93b, 1e3831d5ea3, 13145582ac2, 4d2dc3e7cfd): every production commit route (exact coverage, a carried
micro-marker, rotation) and a restated in-flight turn, read through ``read_transcript`` instead of legacy's
``messages`` table.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from agent.compaction.conversation_compression_archive import commit_compaction, coverage_for_commit
from agent.message_metadata import INFLIGHT_TASK_RESTATEMENT
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # noqa: F401 -- the sqlite-v2 store fixture

SID = SessionId("sess1")
CHILD = SessionId("sess1-child")
BASE_TS = 1_700_000_000.0
SUMMARY_TEXT = "[CONTEXT COMPACTION] summary of the earlier turns"


def _summary(content: str = SUMMARY_TEXT) -> dict:
    """Production summaries set ``_compressed_summary`` and carry no timestamp."""
    return {"role": "user", "content": content, "_compressed_summary": True}


def _active(store: Any, session_id: SessionId = SID) -> list[Any]:
    return sorted(store.messages.read_transcript(session_id), key=lambda r: int(r.id))


def _hoisted_summaries(rows: list[Any]) -> list[Any]:
    """The reporter's check: a live summary whose timestamp is after a later-id live row."""
    return [s.id for i, s in enumerate(rows) if s.compressed_summary
            and any(s.timestamp > t.timestamp for t in rows[i + 1:])]


def _assert_id_matches_timestamp_order(rows: list[Any]) -> None:
    assert [r.id for r in rows] == [r.id for r in sorted(rows, key=lambda r: (r.timestamp, int(r.id)))]


def _seed(store: Any, n: int = 4) -> None:
    for i in range(n):
        store.messages.append(SID, NewMessage("user" if i % 2 == 0 else "assistant", f"old turn {i}",
                                              timestamp=BASE_TS + i))


def _route_exact_coverage(store: Any) -> SessionId:
    """A gap row (2) the compressor never held is cloned after the summary of rows 1, 3, 4."""
    _seed(store)
    loaded = store.messages.read_conversation(SID, ConversationRequest(include_row_ids=True))
    held = [loaded[i].as_openai_message() for i in (0, 2, 3)]
    covered, unresolved = coverage_for_commit(None, SID, held, persistence=store)
    assert covered == [held[0]["_row_id"], held[1]["_row_id"], held[2]["_row_id"]]
    commit_compaction(None, store, SID, [_summary()], covered_ids=covered, unresolved_held=unresolved)
    return SID


def _route_micro_marker(store: Any) -> SessionId:
    """Micro-compaction keeps prefix + marker + suffix at one equal timestamp."""
    for i, content in enumerate(("kept prefix", "summarised a", "summarised b", "kept suffix")):
        store.messages.append(SID, NewMessage("user" if i % 2 == 0 else "assistant", content, timestamp=BASE_TS))
    held = [m.as_openai_message() for m in store.messages.read_conversation(
        SID, ConversationRequest(include_row_ids=True))]
    marker = {"role": "assistant", "content": SUMMARY_TEXT, "_compressed_summary": True}
    commit_compaction(None, store, SID, [held[0], marker, held[3]], carried_messages=[held[0], held[3]])
    return SID


def _route_rotation(store: Any) -> SessionId:
    """Rows appended during the summary call are cloned into the child after its handoff."""
    store.messages.append(SID, NewMessage("user", "old turn 0", timestamp=BASE_TS))
    watermark = store.messages.active_watermark(SID).last_active
    store.messages.append(SID, NewMessage("user", "steer during the summary call", timestamp=BASE_TS + 1))
    store.lineage.publish_compression_child(
        SID, CompressionChild(session_id=CHILD, source="test"), [NewMessage.from_live(_summary())],
        require_compression_lease=False, watermark=watermark)
    return CHILD


@pytest.mark.parametrize("route", [
    _route_exact_coverage, _route_micro_marker, _route_rotation,
], ids=["exact_coverage", "micro_marker", "rotation"])
def test_summary_sorts_before_every_later_row_through_production_commit(store: Any, route: Any) -> None:
    """Every commit route stamps the summary no later than any row it writes after it, including rows cloned after
    the replacement list."""
    store.sessions.create(NewSession(SID, "test"))
    live = _active(store, route(store))
    assert any(r.compressed_summary for r in live)
    _assert_id_matches_timestamp_order(live)
    assert _hoisted_summaries(live) == []


def test_restated_inflight_turn_still_gets_compaction_time(store: Any) -> None:
    """A standalone restatement is new at the compaction boundary (not a summary)."""
    store.sessions.create(NewSession(SID, "test"))
    _seed(store)
    tail = [NewMessage(r.role, r.content, timestamp=r.timestamp, message_uid=r.message_uid)
            for r in _active(store)[-2:]]
    restated = NewMessage("user", "[Current task]\nfinish the job",
                          display_metadata={INFLIGHT_TASK_RESTATEMENT: True})
    before = time.time()
    store.messages.compact(SID, [NewMessage.from_live(_summary()), *tail, restated], carried_tail_count=2)

    live = _active(store)
    assert [r.content for r in live] == [SUMMARY_TEXT, "old turn 2", "old turn 3", "[Current task]\nfinish the job"]
    _assert_id_matches_timestamp_order(live)
    summary, last_tail, replay = live[0], live[2], live[3]
    assert summary.compressed_summary
    assert not replay.compressed_summary
    assert replay.timestamp >= before
    assert replay.timestamp > last_tail.timestamp
    assert summary.timestamp < live[1].timestamp
