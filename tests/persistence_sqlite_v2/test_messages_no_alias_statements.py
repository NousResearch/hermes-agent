"""The messages family: the statements of the messages, lineage,
usage and analytics files name neither ``session_aliases`` nor a segment column, and the usage writers write no
segment (``usage.segment`` and its ledger trigger term are gone from the schema).
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from typing import Iterator

import pytest

from persistence.sqlite_v2 import _lineage, _usage_buffer, sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.conversation import usage

# Each module registers its statements on import (workers.executions declares workers.exec.route_facts from
# usage.SESSION_FACTS).
for _module in ("_messages_edits", "_messages_log", "_messages_reads", "_messages_rewrites", "_messages_rows",
                "_messages_transcript", "_paging", "lineage", "messages", "usage_analytics"):
    importlib.import_module(f"persistence.sqlite_v2.conversation.{_module}")
importlib.import_module("persistence.sqlite_v2.workers.executions")

# Every registered statement of the family's files that named an alias or a segment column at the stack base, and
# workers.exec.route_facts, assembled from the family's SESSION_FACTS fragment.
REWRITTEN = (
    "lineage.resolve",
    "messages.append.fence",
    "messages.page.latest", "messages.page.oldest", "messages.page.latest.in_write", "messages.page.oldest.in_write",
    "messages.rows.by_ids", "messages.rows.by_ids.in_write",
    "messages.ids", "messages.count.view", "messages.revision", "messages.cursor_state",
    "messages.platform_id", "messages.gateway_owner", "messages.cooldown.read", "messages.latest_role",
    "messages.edit.resolve", "messages.cooldown.record",
    "messages.rewrite.prefix",
    "messages.segment.shown_copy", "messages.segment.copies",
    "messages.page.after_seq",
    "messages.lineage.carried_across",
    "lineage.tip.probe", "lineage.root_climb", "lineage.legacy_edges", "lineage.child.link",
    "lineage.counters.compaction_fallback_streak", "lineage.counters.compaction_ineffective_count",
    "lineage.counters.compaction_overload_streak", "lineage.counters.compaction_recovery_deadline",
    "lineage.counters.overload_increment",
    "usage.prefix.facets", "usage.call.insert", "usage.queue.target",
    "usage_analytics.by_model", "usage_analytics.totals.model", "usage_analytics.by_route",
    "usage_analytics.tool_calls_by_route", "usage_analytics.insight.sessions", "usage_analytics.insight.sessions.source",
    "workers.exec.route_facts",
    "usage.buffer.flush", "usage.buffer.flush_inherit",
)

_ALIAS_OR_SEGMENT = re.compile(r"session_aliases|\bsegment\b|from_segment|origin_segment", re.IGNORECASE)


@pytest.mark.parametrize("name", REWRITTEN)
def test_the_statement_names_no_alias_and_no_segment_column(name: str):
    assert _ALIAS_OR_SEGMENT.findall(sql_registry.get(name).sql) == []


@pytest.fixture
def holder(tmp_path: Path) -> Iterator[StoreHolder]:
    h = StoreHolder(tmp_path / "state.db")
    try:
        yield h
    finally:
        h.close()


def _seed(conn) -> None:
    conn.execute("INSERT INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
    conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES ('s1', 'uid:1', 'cli', 1)")


def test_resolve_answers_a_session_id_and_nothing_else(holder: StoreHolder):
    with holder.write_txn() as conn:
        _seed(conn)
    with holder.read() as conn:
        assert _lineage.resolve_session_id(conn, "s1") == "s1"
        assert _lineage.resolve_session_id(conn, "nope") is None
        assert _lineage.resolve_session_id(conn, "") is None


_TURN = ("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
         "payload_digest, admitted_at) VALUES (?1, 's1', ?2, 'uid:1', ?1, 'queue', 'queued', '{}', 'd', 1)")


def test_the_usage_writers_leave_segment_unset_and_the_ledger_takes_the_turn_delete(holder: StoreHolder):
    """Every usage writer of the family lands its row, and the one update the ledger allows (the turn's ON DELETE SET
    NULL) passes ``usage_append_only`` (the segment column and its term are gone)."""
    with holder.write_txn() as conn:
        _seed(conn)
        for ordinal, tid in enumerate(("t1", "t2", "t3"), 1):
            conn.execute(_TURN, (tid, ordinal))
    buffer = _usage_buffer.UsageBuffer()
    buffer.enqueue({"session_id": "s1", "turn_id": "t1", "at": 1.0, "input_tokens": 3})              # usage.buffer.flush
    buffer.enqueue({"session_id": "s1", "turn_id": "t2", "at": 2.0, "input_tokens": 5}, inherit=True)  # ..._inherit
    with holder.write_txn() as conn:
        token = buffer.flush_in_txn(conn)
        conn.execute(usage._CALL_ROW, ("s1", "t3", 3.0, "m", "p", None, None, "", 1, 7, 0, 0, 0, 0, None, None, None,
                                       None, None))                                                  # usage.call.insert
    buffer.ack_committed(token)
    with holder.read() as conn:
        assert conn.execute("SELECT turn_id, input_tokens FROM usage ORDER BY id").fetchall() == [
            ("t1", 3), ("t2", 5), ("t3", 7)]
    with holder.write_txn() as conn:
        conn.execute("DELETE FROM turns")
    with holder.read() as conn:
        assert conn.execute("SELECT turn_id, input_tokens FROM usage ORDER BY id").fetchall() == [
            (None, 3), (None, 5), (None, 7)]


def test_the_usage_buffer_refuses_a_segment_column():
    with pytest.raises(ValueError, match="unknown usage columns: \\['segment'\\]"):
        _usage_buffer.UsageBuffer().enqueue({"session_id": "s1", "at": 1.0, "segment": "seg"})
