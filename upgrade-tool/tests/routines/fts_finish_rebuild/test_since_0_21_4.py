import pytest

from hermes_upgrade.passes import registry
from hermes_upgrade.passes.plan import PLANS


def _finish(db, state, *, target="0.22.5"):
    state.target = target
    slot = next(s for s in PLANS[state.target]["state-open"] if s.routine == "fts-finish-rebuild")
    from hermes_upgrade.passes.state_open import VARIANTS

    action = next((v.run for v in VARIANTS if (v.routine, v.since) == (slot.routine, slot.since)), None)
    assert action is not None, registry.coverage()[state.target]
    action(db, state)


def test_id_windows_commit_sparse_progress_before_later_failure(db, state, search):
    db.executescript("""
        DROP TRIGGER messages_fts_insert;
        DROP TRIGGER messages_fts_trigram_insert;
        INSERT INTO messages(id,session_id,role,content)
            VALUES (10,'s','user','early'),(2000,'s','user','late');
        INSERT INTO state_meta VALUES ('fts_rebuild_high_water','2000'),('fts_rebuild_progress','0');
        CREATE TRIGGER reject_late BEFORE UPDATE ON state_meta
            WHEN new.key='fts_rebuild_progress' AND CAST(new.value AS INTEGER)>=2000
            BEGIN SELECT RAISE(ABORT,'late chunk failed'); END;
    """)
    _finish(db, state)
    assert state.held
    assert dict(db.execute("SELECT key,value FROM state_meta")) == {
        "fts_rebuild_high_water": "2000",
        "fts_rebuild_progress": "1500",
    }
    assert db.execute("SELECT id FROM messages_fts_docsize").fetchall() == [(10,)]
    assert db.execute("SELECT id FROM messages_fts_trigram_docsize").fetchall() == [(10,)]


def test_projection_and_boundary_sweep(db, state, search):
    db.executescript("""
        DROP TRIGGER messages_fts_insert;
        DROP TRIGGER messages_fts_trigram_insert;
        INSERT INTO sessions(id,source,started_at) VALUES ('cron','cron',0);
        INSERT INTO messages(id,session_id,role,content) VALUES
            (1,'s','user','first'),(3,'s','tool',replace(hex(zeroblob(4096)), '0','a') || ' tailword'),
            (2000,'cron','user','crontext'),(3000,'s','user','boundary'),(3001,'s','user','outside');
        INSERT INTO messages_fts(rowid,content) VALUES (1,'first');
        INSERT INTO messages_fts_trigram(rowid,content) VALUES (1,'first');
        INSERT INTO state_meta VALUES ('fts_rebuild_high_water','2000'),('fts_rebuild_progress','1');
    """)
    _finish(db, state)
    assert not state.held
    assert db.execute("SELECT id FROM messages_fts_docsize ORDER BY id").fetchall() == [
        (1,),
        (3,),
        (2000,),
        (3000,),
    ]
    assert db.execute("SELECT id FROM messages_fts_trigram_docsize ORDER BY id").fetchall() == [(1,), (3000,)]
    assert db.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'tailword'").fetchall() == []
    assert db.execute("SELECT * FROM state_meta").fetchall() == []


@pytest.mark.parametrize(
    "high,low,settled",
    [
        ("0", None, True),
        ("0", "bad", False),
        ("4", None, False),
        ("bad", "0", False),
        ("4", "4", True),
        ("-1", "0", True),
    ],
)
def test_terminal_frontier(db, state, search, high, low, settled):
    db.execute("INSERT INTO state_meta VALUES ('fts_rebuild_high_water',?)", (high,))
    if low is not None:
        db.execute("INSERT INTO state_meta VALUES ('fts_rebuild_progress',?)", (low,))
    before = db.execute("SELECT * FROM state_meta").fetchall()
    _finish(db, state)
    assert state.held is not settled
    assert db.execute("SELECT * FROM state_meta").fetchall() == ([] if settled else before)


@pytest.mark.parametrize("target", ("0.22.5", "0.22.7"))
def test_terminal_sweep_includes_first_id_strictly_inside_lower_bound(db, state, search, target):
    db.executescript("""
        INSERT INTO state_meta VALUES ('fts_rebuild_high_water','2000'),('fts_rebuild_progress','2000');
        DROP TRIGGER messages_fts_insert;
        DROP TRIGGER messages_fts_trigram_insert;
        INSERT INTO messages(id,session_id,role,content) VALUES (1001,'s','user','inside');
    """)
    # The tagged sweep uses m.id > H-1000 (v0.22.5 search:281-305; v0.22.7 search:342-381).
    _finish(db, state, target=target)
    assert not state.held
    for name in ("messages_fts", "messages_fts_trigram"):
        assert db.execute(f"SELECT rowid FROM {name} WHERE {name} MATCH 'inside'").fetchall() == [(1001,)]
        db.execute(f"INSERT INTO {name}({name},rank) VALUES('integrity-check',1)")


@pytest.mark.parametrize(
    "rejected,expected_progress,expected_postings", ((5000, "0", (0, None)), (5010, "5000", (500, 5000)))
)
def test_row_count_window_commits_exactly_500_sparse_messages_before_failure(
    db, state, search, rejected, expected_progress, expected_postings
):
    db.executescript(f"""
        DROP TRIGGER messages_fts_insert;
        DROP TRIGGER messages_fts_trigram_insert;
        WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<501)
        INSERT INTO messages(id,session_id,role,content) SELECT i*10,'s','user','sparse' FROM n;
        INSERT INTO state_meta VALUES('fts_rebuild_high_water','5010'),('fts_rebuild_progress','0');
        CREATE TRIGGER reject_late BEFORE UPDATE ON state_meta
            WHEN new.key='fts_rebuild_progress' AND CAST(new.value AS INTEGER)>={rejected}
            BEGIN SELECT RAISE(ABORT,'late chunk failed'); END;
    """)
    # v0.22.6:hermes_state_search.py:442-464 finds the 500th row, not the 500th ID.
    _finish(db, state, target="0.22.6")
    assert state.held
    (progress,), = db.execute("SELECT value FROM state_meta WHERE key='fts_rebuild_progress'").fetchall()
    assert progress == expected_progress
    for name in ("messages_fts", "messages_fts_trigram"):
        assert db.execute(f"SELECT count(*),max(id) FROM {name}_docsize").fetchone() == expected_postings
