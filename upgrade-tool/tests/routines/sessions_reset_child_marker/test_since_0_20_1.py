import sqlite3

import pytest

from hermes_upgrade.lib.sqlitex import transaction
from hermes_upgrade.routines.sessions_reset_child_marker import stamp_for_reopen


def fixture(db):
    db.executescript("""
        CREATE TABLE sessions(id TEXT PRIMARY KEY, parent_session_id TEXT, session_key TEXT,
            end_reason TEXT, model_config TEXT, source TEXT, started_at REAL);
        INSERT INTO sessions VALUES('p',NULL,'k','daily',NULL,'telegram',10),
            ('q',NULL,'k','daily',NULL,'telegram',10),
            ('a','p','k',NULL,NULL,'telegram',12), ('other','q','k',NULL,NULL,'telegram',12);
    """)


@pytest.mark.parametrize("target", ["0.20.1", "0.21.1", "0.21.2", "1.0.2"])
def test_original_marker_lookup_preserves_json5_and_jsonb_only_on_early_targets(db, target):
    fixture(db)
    db.execute("INSERT INTO sessions VALUES ('json5','p','k',NULL,?,NULL,11)", ('{_reset_from:"prior"}',))
    db.execute(
        "INSERT INTO sessions VALUES ('jsonb','p','k',NULL,jsonb(?),NULL,11)", ('{"_reset_from":"prior"}',)
    )
    sql = "SELECT id,typeof(model_config),model_config FROM sessions WHERE id LIKE 'json%' ORDER BY id"
    before = db.execute(sql).fetchall()
    with transaction(db):
        stamp_for_reopen(db, target, "p")
    expected = (
        before
        if target in {"0.20.1", "0.21.1"}
        else [("json5", "text", '{"_reset_from":"p"}'), ("jsonb", "text", '{"_reset_from":"p"}')]
    )
    assert db.execute(sql).fetchall() == expected
    assert db.execute("SELECT model_config FROM sessions WHERE id='other'").fetchone() == (None,)


@pytest.mark.parametrize("key", ["different", "", None])
def test_malformed_excluded_sibling_raises_only_before_guarded_lookup(db, key):
    fixture(db)
    db.execute("INSERT INTO sessions VALUES ('bad','p',?,NULL,'{',NULL,12)", (key,))
    with pytest.raises(sqlite3.OperationalError, match="malformed JSON"), transaction(db):
        stamp_for_reopen(db, "0.21.1", "p")
    assert db.execute("SELECT model_config FROM sessions WHERE id='a'").fetchone() == (None,)
    with transaction(db):
        stamp_for_reopen(db, "0.21.2", "p")
    assert db.execute("SELECT model_config FROM sessions WHERE id='a'").fetchone() == ('{"_reset_from":"p"}',)


@pytest.mark.parametrize("action", ["FAIL", "ROLLBACK"])
def test_trigger_failure_rolls_back_whole_selected_reopen_and_not_next_parent(db, action):
    fixture(db)
    db.execute("INSERT INTO sessions VALUES ('z','p','k',NULL,NULL,NULL,12)")
    db.execute(f"""CREATE TRIGGER broken BEFORE UPDATE OF model_config ON sessions WHEN old.id='z'
        BEGIN SELECT RAISE({action}, 'caller error'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="caller error"), transaction(db):
        db.execute("UPDATE sessions SET started_at=9 WHERE id='p'")
        stamp_for_reopen(db, "1.0.2", "p")
        db.execute("UPDATE sessions SET end_reason=NULL WHERE id='p'")
    assert db.execute("SELECT started_at,end_reason FROM sessions WHERE id='p'").fetchone() == (10, "daily")
    assert db.execute("SELECT model_config FROM sessions WHERE parent_session_id='p'").fetchall() == [
        (None,),
        (None,),
    ]
    with transaction(db):
        stamp_for_reopen(db, "1.0.2", "q")
    assert db.execute("SELECT model_config FROM sessions WHERE id='other'").fetchone() == (
        '{"_reset_from":"q"}',
    )


def test_early_literal_update_adds_marker_on_branch_but_not_different_key(db):
    fixture(db)
    db.execute("INSERT INTO sessions VALUES ('out','p','other',NULL,NULL,NULL,12)")
    db.execute("UPDATE sessions SET model_config=? WHERE id='a'", ('{"_branched_from":"p"}',))
    with transaction(db):
        stamp_for_reopen(db, "0.20.1", "p")
    assert dict(db.execute("SELECT id,model_config FROM sessions WHERE parent_session_id='p'")) == {
        "a": '{"_branched_from":"p","_reset_from":"p"}',
        "out": None,
    }
