"""Detached-result dedup lookups read only the lineage, through indexes, whatever the planner statistics say.

``append_completion_note`` and ``append_delegation_delivery`` look for an earlier copy of the same result
across the compression lineage inside the writer transaction. As one recursive join, the planner could read
it with ``SCAN m`` (every message in the store), and with the join order pinned it could scan ``sessions`` for
every compression-ended session at each lineage step, depending on the SQLite version and sqlite_stat1, holding
the writer meanwhile (the symptom reported in #157132).
"""

import re
import sqlite3

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.detached_results import append_completion_note, append_delegation_delivery
from persistence.sqlite.conversation._store.messages import append_messages_batch
from persistence.sqlite.conversation._store.sessions import create_session, end_session

# A realistic stale sqlite_stat1: an analysis taken before idx_messages_session_id existed, when the store was
# far smaller.
_STALE_STATS = (
    ("messages", "idx_messages_session", "220825 72 1"),
    ("sessions", "idx_sessions_parent", "4025 15"),
    ("sessions", "idx_sessions_source", "4025 4"),
    ("sessions", "idx_sessions_started", "4025 1"),
    ("sessions", "idx_sessions_title_unique", "586 1"),
    ("sessions", "sqlite_autoindex_sessions_1", "4025 1"),
)


def _analyze(path, stale=False):
    raw = sqlite3.connect(path)
    raw.execute("ANALYZE")
    if stale:
        raw.execute("DELETE FROM sqlite_stat1 WHERE tbl IN ('messages', 'sessions')")
        raw.executemany("INSERT INTO sqlite_stat1(tbl, idx, stat) VALUES (?, ?, ?)", _STALE_STATS)
    raw.commit()
    raw.close()


def _seed(path, stats):
    """Six sessions; s3 was compressed out of s2. ``fresh``: analysed as seeded. ``stale``: an old analysis.
    ``grown``: analysed while the store held one session, never refreshed."""
    db = StoreHolder(path)
    for i in range(6):
        sid = f"s{i}"
        create_session(db, sid, "cli", parent_session_id="s2" if sid == "s3" else None)
        append_messages_batch(db, sid, [
            {"role": "user" if j % 2 == 0 else "assistant", "content": f"{sid} message {j}", "timestamp": 1_000 + j}
            for j in range(30)
        ])
        if sid == "s2":
            end_session(db, sid, "compression")
        if i == 0 and stats == "grown":
            _analyze(path)
    db.close()
    if stats in ("fresh", "stale"):
        _analyze(path, stale=stats == "stale")


_APPENDS = {
    "completion_note": lambda db: append_completion_note(db, "s3", "adm-1", "job finished", "completion_note", {}),
    "delegation_delivery": lambda db: append_delegation_delivery(
        db, "s3", "delegate done", {"delegation_id": "d-1", "delivery_notice": ""}),
}


@pytest.mark.parametrize("stats", ["fresh", "grown", "stale"])
@pytest.mark.parametrize("append", sorted(_APPENDS))
def test_a_detached_result_lookup_never_scans_a_table(tmp_path, monkeypatch, stats, append):
    path = tmp_path / "state.db"
    _seed(path, stats)
    statements = []
    real_connect = sqlite3.connect

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    db = StoreHolder(path)
    statements.clear()
    first = _APPENDS[append](db)  # a miss walks s3, then s2
    again = _APPENDS[append](db)  # the replay finds its copy in s3
    db.close()
    monkeypatch.undo()

    assert first == again
    reads = [s for s in statements if s.lstrip().upper().startswith(("SELECT", "WITH"))]
    plan_conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    plans = {sql: [row[3] for row in plan_conn.execute("EXPLAIN QUERY PLAN " + sql)] for sql in reads}
    plan_conn.close()
    # Every read inside the writer transaction, each on its own, so one good plan cannot mask a bad one.
    assert {sql: [p for p in plan if p.startswith("SCAN") and p != "SCAN CONSTANT ROW"] for sql, plan in plans.items()
            if any(p.startswith("SCAN") and p != "SCAN CONSTANT ROW" for p in plan)} == {}
    message_reads = [p for plan in plans.values() for p in plan if re.match(r"(SEARCH|SCAN) m\b", p)]
    assert message_reads and all(
        re.match(r"SEARCH m USING (COVERING )?INDEX idx_messages_session\w* \(session_id=\?", p) for p in message_reads)


_REPLAYS = {
    "completion_note": (
        {"display_kind": "completion_note", "display_metadata": {"completion_admission": "adm-1"}},
        lambda db: append_completion_note(db, "z-child", "adm-1", "replay", "completion_note", {})),
    "delegation_delivery": (
        {"display_kind": "async_delegation_complete", "display_metadata": {"delegation_id": "d-1"}},
        lambda db: append_delegation_delivery(db, "z-child", "replay", {"delegation_id": "d-1"})),
}


@pytest.mark.parametrize("append", sorted(_REPLAYS))
def test_a_replay_stops_at_the_first_copy_on_its_way_up_the_lineage(tmp_path, append):
    """The lookup walks the session first, then its compression ancestors, and stops at the first copy: an
    identical match with a lower message id in the parent must not win on an analysed store."""
    path = tmp_path / "state.db"
    db = StoreHolder(path)
    shape, replay = _REPLAYS[append]
    create_session(db, "a-parent", "cli")
    append_messages_batch(db, "a-parent", [{"role": "user", "content": "legacy", "timestamp": 1_000, **shape}])
    end_session(db, "a-parent", "compression")
    create_session(db, "z-child", "cli", parent_session_id="a-parent")
    append_messages_batch(db, "z-child", [{"role": "user", "content": "done", "timestamp": 2_000, **shape}])
    db.close()
    raw = sqlite3.connect(path)
    (copy,) = raw.execute("SELECT id FROM messages WHERE session_id = 'z-child'").fetchone()
    raw.commit()
    raw.close()
    _analyze(path)
    db = StoreHolder(path)
    assert replay(db) == copy
    db.close()


@pytest.mark.parametrize("append", sorted(_REPLAYS))
def test_malformed_metadata_in_a_parent_does_not_block_delivery_or_replay(tmp_path, append):
    db = StoreHolder(tmp_path / "state.db")
    shape, replay = _REPLAYS[append]
    try:
        create_session(db, "a-parent", "cli")
        append_messages_batch(db, "a-parent", [{"role": "user", "content": "legacy", "timestamp": 1_000, **shape}])
        writer = db._conn
        assert writer is not None
        writer.execute("UPDATE messages SET display_metadata = '{bad' WHERE session_id = 'a-parent'")
        writer.commit()
        end_session(db, "a-parent", "compression")
        create_session(db, "z-child", "cli", parent_session_id="a-parent")

        first = replay(db)
        assert replay(db) == first
        rows = writer.execute("SELECT id FROM messages WHERE session_id = 'z-child'").fetchall()
        assert [row[0] for row in rows] == [first]
    finally:
        db.close()
