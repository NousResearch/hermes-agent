"""A detached-result dedupe reads the lineage before it takes the state.db writer (#157132).

A miss has to read every row of every session in the compression lineage. Inside the writer transaction that
held the in-process writer mutex for as long as the read took (minutes on large stores), so every other
writer timed out. The lineage is now read on a reader first; the writer transaction re-checks only rows
committed since that read, which still keeps the check-and-insert race-free across processes.
"""

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import detached_results
from persistence.sqlite.conversation._store.detached_results import append_completion_note
from persistence.sqlite.conversation._store.messages import append_messages_batch
from persistence.sqlite.conversation._store.sessions import create_session, end_session


def _seed_lineage(path):
    db = StoreHolder(path)
    create_session(db, "parent", "cli")
    append_messages_batch(db, "parent", [{"role": "user", "content": f"p{i}", "timestamp": 1_000 + i} for i in range(600)])
    end_session(db, "parent", "compression")
    create_session(db, "child", "cli", parent_session_id="parent")
    append_messages_batch(db, "child", [{"role": "user", "content": f"c{i}", "timestamp": 2_000 + i} for i in range(40)])
    db.close()


def test_the_writer_never_reads_the_whole_lineage(tmp_path, monkeypatch):
    """Under the writer a miss re-checks only rows committed since the pre-check: its lineage lookups there cost
    fewer VM steps than the lineage has rows, and a replay runs none. With no pooled reader the pre-check is
    skipped, never degraded onto the writer connection under the writer mutex."""
    path = tmp_path / "state.db"
    _seed_lineage(path)
    db = StoreHolder(path)
    writer = db._conn
    assert writer is not None
    steps = [0]
    starts = []  # (sql, VM steps executed on the writer before it), the writer connection only

    def count_step():
        steps[0] += 1
        return 0

    writer.set_progress_handler(count_step, 1)
    writer.set_trace_callback(lambda sql: starts.append((sql, steps[0])))

    def lookup_steps():
        bounds = [at for _, at in starts[1:]] + [steps[0]]
        return [end - at for (sql, at), end in zip(starts, bounds) if "FROM messages m" in sql]

    try:
        first = append_completion_note(db, "child", "adm-1", "job finished", "completion_note", {})
        work = lookup_steps()
        assert len(work) == 2 and sum(work) < 640, work  # both lineage sessions, 640 rows between them
        starts.clear()
        assert append_completion_note(db, "child", "adm-1", "replay", "completion_note", {}) == first
        assert lookup_steps() == []  # a replay never takes the writer
        writer_reads = []
        monkeypatch.setattr(db, "_checkout_read_conn", lambda: None)  # every pooled reader busy or unopenable
        monkeypatch.setattr(db._read_budget, "note_writer_read", lambda: writer_reads.append(1))
        append_completion_note(db, "child", "adm-2", "job finished", "completion_note", {})
        assert writer_reads == []
    finally:
        writer.set_trace_callback(None)
        writer.set_progress_handler(None, 1)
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


def test_a_card_note_changed_after_the_precheck_is_not_a_duplicate(tmp_path, monkeypatch):
    """The pre-read's hit is only a hint: by the time the writer runs, that row may no longer be this card."""
    path = tmp_path / "state.db"
    _seed_lineage(path)
    db = StoreHolder(path)
    card = {"plugin_id": "plugin", "card_id": "one"}

    def record():
        return detached_results.record_plugin_card(db, "child", "line", "One", card, existing_only=False, wait_for=None)

    real_precheck = detached_results._precheck_lineage

    def precheck_then_change(*args, **kwargs):
        result = real_precheck(*args, **kwargs)
        assert result[0] is not None
        db._execute_write(lambda conn: conn.execute("UPDATE messages SET display_kind = NULL WHERE id = ?", (result[0],)))
        return result

    try:
        assert (record(), record()) == ("created", "duplicate")
        monkeypatch.setattr(detached_results, "_precheck_lineage", precheck_then_change)
        assert record() == "created"
    finally:
        db.close()
