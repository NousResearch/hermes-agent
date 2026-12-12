import sqlite3

import pytest

from hermes_upgrade.passes.api import StopMember
from hermes_upgrade.routines.fts_reconcile_cjk import since_0_21_3 as cjk


@pytest.mark.parametrize("names", [(), ("insert",), ("insert", "delete", "update")])
def test_unavailable_keeps_claim_and_marks_only_actual_detach(db, state, search, names):
    # Install the tagged native catalog row without executing a tokenizer or a substitute index.
    db.executescript("""
        CREATE VIEW messages_fts_cjk_src AS SELECT * FROM messages WHERE role <> 'tool';
        CREATE TABLE messages_fts_cjk(content,tool_name,tool_calls);
        PRAGMA writable_schema=ON;
        UPDATE sqlite_schema SET sql='CREATE VIRTUAL TABLE messages_fts_cjk USING fts5('
            || 'content,tool_name,tool_calls,content=''messages_fts_cjk_src'',content_rowid=''id'','
            || 'tokenize=''cjk_unicode61'')' WHERE name='messages_fts_cjk';
        PRAGMA writable_schema=RESET;
        INSERT INTO state_meta VALUES ('fts_cjk_rebuild_high_water','8'),('fts_cjk_rebuild_progress','4');
        CREATE TRIGGER cjk_unrelated AFTER INSERT ON messages BEGIN SELECT 1; END;
    """)
    for suffix in names:
        db.execute(f"CREATE TRIGGER messages_fts_cjk_{suffix} AFTER {suffix} ON messages BEGIN SELECT 1; END")
    assert cjk.pending(db, state) is bool(names)
    cjk.run(db, state)
    assert not cjk.pending(db, state)
    rows = dict(db.execute("SELECT key,value FROM state_meta"))
    assert rows == {"fts_cjk_rebuild_high_water": "8", "fts_cjk_rebuild_progress": "4"} | (
        {"fts_cjk_stale": "1"} if names else {}
    )
    assert db.execute("SELECT type FROM sqlite_schema WHERE name='messages_fts_cjk_src'").fetchone() == (
        "view",
    )
    assert db.execute("SELECT sql FROM sqlite_schema WHERE name='cjk_unrelated'").fetchone()
    cjk.run(db, state)
    assert dict(db.execute("SELECT key,value FROM state_meta")) == rows


def test_breadcrumb_failure_leaves_trigger_live(db, state, search):
    db.executescript("""
        CREATE TABLE messages_fts_cjk(content);
        CREATE TRIGGER messages_fts_cjk_insert AFTER INSERT ON messages BEGIN SELECT 1; END;
    """)
    state._slot = "fts-reconcile-cjk"

    def authorizer(action, *_args):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_INSERT and _args[0] == "state_meta" else 0

    # An authorizer denial is DatabaseError, not the OperationalError that the release catches.
    db.set_authorizer(authorizer)
    with pytest.raises(StopMember):
        cjk.run(db, state)
    db.set_authorizer(None)
    assert cjk.pending(db, state)
    assert db.execute("SELECT * FROM state_meta").fetchall() == []


def test_operational_error_is_suppressed_but_detach_stays_pending(db, state, search):
    db.executescript("""
        CREATE TABLE messages_fts_cjk(content);
        CREATE TRIGGER messages_fts_cjk_insert AFTER INSERT ON messages BEGIN SELECT 1; END;
        DROP TABLE state_meta;
    """)
    state._slot = "fts-reconcile-cjk"
    cjk.run(db, state)
    assert cjk.pending(db, state)
    assert state._caught == {"fts-reconcile-cjk": {"OperationalError"}}
