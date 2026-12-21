import pytest

from hermes_upgrade.routines.fts_narrow_update_triggers import since_0_21_4 as narrow


@pytest.mark.parametrize("inline", [False, True])
def test_broad_trigger_narrows_and_cjk_collisions_depend_on_layout(db, state, search, seed_search, inline):
    if inline:
        db.executescript("""
            DROP TABLE messages_fts;
            DROP TABLE messages_fts_trigram;
            DROP VIEW messages_fts_src;
            DROP VIEW messages_fts_trigram_src;
            DROP TRIGGER messages_fts_insert;
            DROP TRIGGER messages_fts_delete;
            DROP TRIGGER messages_fts_update;
            DROP TRIGGER messages_fts_trigram_insert;
            DROP TRIGGER messages_fts_trigram_delete;
            DROP TRIGGER messages_fts_trigram_update;
        """)
        seed_search(legacy=True)
    db.executescript("""
        DROP TRIGGER messages_fts_update;
        CREATE TRIGGER messages_fts_update AFTER UPDATE
            ON messages BEGIN SELECT 1; END;
        CREATE TRIGGER messages_fts_cjk_update AFTER UPDATE ON messages BEGIN SELECT 2; END;
    """)
    assert narrow.pending(db, state)
    narrow.run(db, state)
    assert not narrow.pending(db, state)
    triggers = dict(db.execute("SELECT name,sql FROM sqlite_schema WHERE type='trigger'"))
    assert "AFTER UPDATE OF" in triggers["messages_fts_update"]
    assert ("messages_fts_cjk_update" in triggers) is inline
    assert db.execute("SELECT value FROM state_meta WHERE key='fts_cjk_stale'").fetchone() == (
        None if inline else ("1",)
    )
