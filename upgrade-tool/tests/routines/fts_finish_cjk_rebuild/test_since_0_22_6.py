import pytest

from hermes_upgrade.routines.fts_finish_cjk_rebuild import since_0_22_6 as finish


@pytest.mark.parametrize("high,progress", [("4", "1"), ("0", "0"), ("bad", "1"), ("4", None)])
def test_unavailable_does_not_consume_frontier(db, state, search, high, progress):
    db.execute("CREATE TABLE messages_fts_cjk_docsize(id INTEGER PRIMARY KEY, sz BLOB)")
    db.execute("INSERT INTO messages_fts_cjk_docsize VALUES (1,x'01')")
    db.execute("INSERT INTO state_meta VALUES ('fts_cjk_rebuild_high_water',?)", (high,))
    if progress is not None:
        db.execute("INSERT INTO state_meta VALUES ('fts_cjk_rebuild_progress',?)", (progress,))
    old = db.execute("SELECT * FROM state_meta ORDER BY key").fetchall()
    assert not finish.pending(db, state)
    finish.run(db, state)
    assert db.execute("SELECT * FROM state_meta ORDER BY key").fetchall() == old
    assert db.execute("SELECT * FROM messages_fts_cjk_docsize").fetchall() == [(1, b"\x01")]
