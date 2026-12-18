"""A detached-result dedupe reads the lineage before it takes the state.db writer (#157132).

A miss has to read every row of every session in the compression lineage. Inside the writer transaction that
held the in-process writer mutex for as long as the read took (minutes on large stores), so every other
writer timed out. The lineage is now read on a reader first; the writer transaction re-checks only rows
committed since that read, which still keeps the check-and-insert race-free across processes.
"""

import re

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import detached_results
from persistence.sqlite.conversation._store.detached_results import append_completion_note
from persistence.sqlite.conversation._store.messages import append_messages_batch
from persistence.sqlite.conversation._store.sessions import create_session, end_session


def _seed_lineage(path):
    db = StoreHolder(path)
    create_session(db, "parent", "cli")
    append_messages_batch(db, "parent", [{"role": "user", "content": f"p{i}", "timestamp": 1_000 + i} for i in range(40)])
    end_session(db, "parent", "compression")
    create_session(db, "child", "cli", parent_session_id="parent")
    append_messages_batch(db, "child", [{"role": "user", "content": f"c{i}", "timestamp": 2_000 + i} for i in range(40)])
    db.close()


def test_the_writer_transaction_reads_only_rows_newer_than_the_precheck(tmp_path):
    path = tmp_path / "state.db"
    _seed_lineage(path)
    db = StoreHolder(path)
    writer = db._conn
    assert writer is not None
    try:
        horizon = writer.execute("SELECT max(id) FROM messages").fetchone()[0]
        writer_sql = []
        writer.set_trace_callback(writer_sql.append)  # the writer connection only, not the read pool
        first = append_completion_note(db, "child", "adm-1", "job finished", "completion_note", {})
        lookups = [s for s in writer_sql if "FROM messages m" in s]
        # Both lineage sessions are re-checked under the writer, each bounded by the precheck's horizon.
        assert len(lookups) == 2
        assert all(re.search(rf"AND m\.id > {horizon} LIMIT 1$", s) for s in lookups), lookups
        writer_sql.clear()
        assert append_completion_note(db, "child", "adm-1", "replay", "completion_note", {}) == first
        assert [s for s in writer_sql if "FROM messages m" in s] == []  # a replay never takes the writer
    finally:
        writer.set_trace_callback(None)
        db.close()


def test_a_copy_committed_after_the_precheck_is_still_found_inside_the_writer(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    _seed_lineage(path)
    db = StoreHolder(path)
    other = StoreHolder(path)  # another gateway process delivering the same result
    real_precheck = detached_results._precheck_lineage
    copies = []

    def precheck_then_race(*args, **kwargs):
        result = real_precheck(*args, **kwargs)
        if args[0] is other:  # the other process's own delivery: no race inside it
            return result
        copies.append(append_completion_note(other, "child", "adm-1", "from the other process", "completion_note", {}))
        return result

    monkeypatch.setattr(detached_results, "_precheck_lineage", precheck_then_race)
    try:
        got = append_completion_note(db, "child", "adm-1", "job finished", "completion_note", {})
        writer = db._conn
        assert writer is not None
        rows = writer.execute("SELECT id FROM messages WHERE json_extract(display_metadata, "
                                "'$.completion_admission') = 'adm-1'").fetchall()
        assert got == copies[0]
        assert [row[0] for row in rows] == [got]
    finally:
        other.close()
        db.close()


def test_without_a_pooled_reader_the_precheck_never_reads_on_the_writer(tmp_path, monkeypatch):
    """A plain read degrades to the writer connection under the writer mutex when no pooled reader is free;
    the pre-check must not, or the whole-lineage read is back under the mutex (it is then left to the writer
    transaction alone, as before)."""
    path = tmp_path / "state.db"
    _seed_lineage(path)
    db = StoreHolder(path)
    writer_reads = []
    monkeypatch.setattr(db, "_checkout_read_conn", lambda: None)  # every pooled reader busy or unopenable
    monkeypatch.setattr(db._read_budget, "note_writer_read", lambda: writer_reads.append(1))
    try:
        first = append_completion_note(db, "child", "adm-1", "job finished", "completion_note", {})
        assert append_completion_note(db, "child", "adm-1", "replay", "completion_note", {}) == first
        assert writer_reads == []
    finally:
        db.close()
