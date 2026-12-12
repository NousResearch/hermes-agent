import pytest

from hermes_upgrade.passes.api import StopMember
from hermes_upgrade.routines.state_declared_schema import since_0_22_3 as schema


def test_legacy_adds_revision_then_installs_deferred_trigger(db, state):
    schema.run_base(db, state)
    db.execute("ALTER TABLE sessions DROP COLUMN transcript_revision")
    db.execute("INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0)")
    db.execute("INSERT INTO messages(session_id,role,content,timestamp) VALUES ('s','user','original',1)")
    saved = []
    state.extra.save_schema_cache = saved.append
    assert schema.pending(db, state)
    schema.run_columns(db, state)
    schema.run_deferred(db, state)
    assert len(saved) == 1
    assert db.execute("SELECT transcript_revision FROM sessions").fetchall() == [(0,)]
    db.execute("UPDATE messages SET content='edited'")
    db.execute("UPDATE messages SET display_kind='annotation'")
    assert db.execute("SELECT transcript_revision FROM sessions").fetchall() == [(1,)]
    assert not schema.pending(db, state)
    cookie = db.execute("PRAGMA schema_version").fetchone()
    schema.run_deferred(db, state)
    assert db.execute("PRAGMA schema_version").fetchone() == cookie


def test_fatal_base_error_stops_after_prior_statements(db, state):
    db.execute("CREATE VIEW messages AS SELECT 1 AS id")
    with pytest.raises(StopMember):
        schema.run_base(db, state)
    assert db.execute("SELECT name FROM sqlite_schema WHERE name='sessions'").fetchone() == ("sessions",)
    assert db.execute("SELECT type FROM sqlite_schema WHERE name='messages'").fetchone() == ("view",)


def test_platform_index_failure_is_suppressed_but_deferred_error_stops(db, state):
    schema.run_base(db, state)
    db.execute("ALTER TABLE messages DROP COLUMN platform_message_id")
    state._slot = "state-declared-schema/deferred"
    schema.run_deferred(db, state)
    assert db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='messages_transcript_revision_update'"
    ).fetchone()
    assert state._caught == {"state-declared-schema/deferred": {"OperationalError"}}
    db.execute("DROP TABLE messages")
    with pytest.raises(StopMember):
        schema.run_deferred(db, state)
