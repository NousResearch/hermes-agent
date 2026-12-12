"""Adversarial inputs derived from the writable path in v0.23.1."""

import json
import sqlite3
from contextlib import closing

import pytest
from test_damage import apply, fixed
from test_state_open import CACHE, execute


class Store:
    def __init__(self, path):
        self.path = path

    def execute(self, sql):
        with closing(sqlite3.connect(self.path, autocommit=True)) as db:
            return db.execute(sql).fetchall()

    def executescript(self, sql):
        with closing(sqlite3.connect(self.path, autocommit=True)) as db:
            db.executescript(sql)


@pytest.fixture
def store(tmp_path):
    assert execute(tmp_path) == [False]
    return Store(tmp_path / "state.db")


@pytest.mark.parametrize("fail", [False, True])
def test_refusal_reclaims_lineage_guards(tmp_path, store, fail):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at,end_reason) VALUES ('root','cli',0,'compression');
        INSERT INTO sessions(id,source,started_at,parent_session_id) VALUES ('child','cli',1,'root');
        INSERT INTO messages(session_id,role,content,timestamp) VALUES ('child','user','prompt',1);
        INSERT INTO messages(session_id,role,content,timestamp,display_kind,display_metadata)
            VALUES ('child','assistant','failure',2,'failed_turn',
                    '{"error_surface":{"code":"content_policy_blocked"}}');
        INSERT INTO compression_locks VALUES ('child','old',0,1),('root','other',0,1);
        INSERT INTO session_turn_leases VALUES ('root','old',0,1),('child','other',0,1);
        DELETE FROM state_meta WHERE key='legacy_refusal_repair';
        """)
    if fail:
        store.execute("""CREATE TRIGGER broken BEFORE UPDATE OF active ON messages
                          BEGIN SELECT RAISE(ABORT,'deactivation failed'); END""")
    result = apply(tmp_path)
    assert [o.message.split(":", 1)[0] for o in result.owed] == (["S09"] if fail else [])
    assert store.execute("SELECT session_id,holder FROM compression_locks ORDER BY 1") == (
        [("child", "old"), ("root", "other")] if fail else [("root", "other")]
    )
    assert store.execute("SELECT conversation_id,holder FROM session_turn_leases ORDER BY 1") == (
        [("child", "other"), ("root", "old")] if fail else [("child", "other")]
    )
    assert store.execute("SELECT active FROM messages ORDER BY id") == [(int(fail),)] * 2


def test_delegate_retag_precedes_uid_and_nonobject_does_not_veto(tmp_path, store):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('parent','cli',0);
        INSERT INTO sessions(id,source,started_at,parent_session_id,model_config) VALUES
            ('delegate','subagent',1,'parent','{}'),('array','subagent',2,'parent','[ 1 ]');
        INSERT INTO messages(session_id,role,content,timestamp) VALUES ('delegate','user','prompt',1);
        UPDATE messages SET message_uid=NULL;
        UPDATE schema_version SET version=32;
        DELETE FROM state_meta WHERE key='message_uid_backfill';
        CREATE TRIGGER retag_before_uid BEFORE UPDATE OF message_uid ON messages
            WHEN (SELECT json_extract(model_config,'$._delegate_from') FROM sessions
                  WHERE id=NEW.session_id) IS NOT 'parent'
            BEGIN SELECT RAISE(ABORT,'UID before delegate retag'); END;
        """)
    assert not apply(tmp_path).owed
    assert store.execute("SELECT version FROM schema_version") == [(33,)]
    assert store.execute("SELECT model_config FROM sessions WHERE id='array'") == [("[1]",)]
    assert store.execute("SELECT length(message_uid) FROM messages") == [(32,)]


def test_cache_hit_defines_missing_columns(tmp_path, store):
    cache = tmp_path / CACHE
    blob = json.loads(cache.read_bytes())
    blob["tables"] = {}
    cache.write_text(json.dumps(blob), encoding="utf-8")
    store.execute("ALTER TABLE sessions DROP COLUMN profile_name")
    assert not apply(tmp_path).owed
    assert store.execute("SELECT name FROM pragma_table_info('sessions') WHERE name='profile_name'") == []


def test_malformed_progress_is_read_before_zero_high_water(tmp_path, store):
    store.execute(
        "INSERT INTO state_meta VALUES ('fts_rebuild_high_water','0'),('fts_rebuild_progress','bad')"
    )
    result = apply(tmp_path)
    assert any(o.message.startswith("F06:") for o in result.owed)
    assert store.execute("SELECT value FROM state_meta WHERE key='fts_rebuild_progress'") == [("bad",)]


def test_fts_failed_second_claim_keeps_first_transaction(tmp_path, store):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
        WITH RECURSIVE n(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM n WHERE i<501)
            INSERT INTO messages(id,session_id,role,content,timestamp) SELECT i,'s','user','sample',i FROM n;
        INSERT INTO messages_fts(messages_fts) VALUES('delete-all');
        INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('delete-all');
        INSERT INTO state_meta VALUES ('fts_rebuild_high_water','501'),('fts_rebuild_progress','0');
        CREATE TRIGGER reject_progress_insert BEFORE INSERT ON state_meta WHEN NEW.key='fts_rebuild_progress'
            BEGIN SELECT RAISE(ABORT,'claim must use UPDATE'); END;
        CREATE TRIGGER reject_last_claim BEFORE UPDATE ON state_meta
            WHEN NEW.key='fts_rebuild_progress' AND NEW.value='501'
            BEGIN SELECT RAISE(ABORT,'second claim'); END;
        """)
    result = apply(tmp_path)
    assert any(o.message.startswith("F06:") for o in result.owed)
    assert store.execute("SELECT value FROM state_meta WHERE key='fts_rebuild_progress'") == [("500",)]
    assert store.execute("SELECT count(*) FROM messages_fts WHERE messages_fts MATCH 'sample'") == [(500,)]


@pytest.mark.parametrize("name", ["MESSAGES_FTS_DATA", "messages_fts_data"])
def test_orphan_does_not_drop_unrecognized_table(tmp_path, store, name):
    store.executescript(f"""
        DROP TABLE messages_fts;
        CREATE TABLE {name}(id INTEGER PRIMARY KEY,block BLOB,important TEXT);
        INSERT INTO {name} VALUES(55,NULL,'preserve');
        """)
    result = apply(tmp_path)
    assert any(o.message.startswith("F04:") for o in result.owed)
    assert store.execute(f"SELECT id,important FROM {name}") == [(55, "preserve")]


def test_cjk_does_not_rename_differently_cased_shadow(tmp_path, store):
    store.executescript("""
        CREATE VIEW messages_fts_cjk_src AS SELECT 1;
        CREATE TABLE MESSAGES_FTS_CJK_DATA(id INTEGER PRIMARY KEY,block BLOB);
        INSERT INTO MESSAGES_FTS_CJK_DATA VALUES(55,X'1234');
        """)
    assert not apply(tmp_path).owed
    assert store.execute("SELECT id,block FROM MESSAGES_FTS_CJK_DATA") == [(55, b"\x12\x34")]
    assert store.execute("SELECT 1 FROM sqlite_master WHERE name='fts_v22_trash_messages_fts_cjk_data'") == []


def test_exact_name_trigger_gap_rebuilds_existing_postings(tmp_path, store):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
        INSERT INTO messages(session_id,role,content,timestamp) VALUES ('s','user','example',0);
        DROP TRIGGER messages_fts_insert;
        CREATE TRIGGER MESSAGES_FTS_INSERT AFTER INSERT ON messages BEGIN SELECT 1; END;
        INSERT INTO messages(session_id,role,content,timestamp) VALUES ('s','user','example',1);
        """)
    apply(tmp_path)
    assert store.execute(
        "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'example' ORDER BY rowid"
    ) == [
        (1,),
        (2,),
    ]


@pytest.mark.parametrize("ancestor", [False, True])
def test_refusal_excludes_already_compacted_lineage(tmp_path, store, ancestor):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at,end_reason) VALUES ('ancestor','cli',0,'compression');
        INSERT INTO sessions(id,source,started_at,parent_session_id) VALUES ('child','cli',1,'ancestor');
        INSERT INTO messages(session_id,role,content,timestamp) VALUES ('child','user','prompt',1);
        INSERT INTO messages(session_id,role,content,timestamp,display_kind,display_metadata)
            VALUES ('child','assistant','failure',2,'failed_turn',
                    '{"error_surface":{"code":"content_policy_blocked"}}');
        DELETE FROM state_meta WHERE key='legacy_refusal_repair';
        """)
    owner = "ancestor" if ancestor else "child"
    store.execute(f"""INSERT INTO messages(session_id,role,content,timestamp,active,compacted,
        display_kind,display_metadata) VALUES ('{owner}','assistant','older',0,0,1,'failed_turn',
        '{{"error_surface":{{"code":"content_policy_blocked"}}}}')""")
    assert execute(tmp_path) == [False]
    assert store.execute(
        "SELECT active,compacted,display_kind FROM messages WHERE id IN (1,2) ORDER BY id"
    ) == [
        (1, 0, None),
        (1, 0, "failed_turn"),
    ]
    assert store.execute("SELECT rewind_count FROM sessions WHERE id='child'") == [(0,)]


def test_trigram_rung_removes_old_postings_but_not_neighbor(tmp_path, store):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('cron','cron',0),('chat','cli',1);
        DROP VIEW messages_fts_trigram_src;
        CREATE VIEW messages_fts_trigram_src AS SELECT id,content,tool_name FROM messages;
        INSERT INTO messages(session_id,role,content,timestamp)
            VALUES ('cron','user','needle excludedabc',0),('chat','user','needle retainedabc',1);
        INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES ('rebuild');
        UPDATE schema_version SET version=29;
        """)
    assert store.execute(
        "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'needle' ORDER BY rowid"
    ) == [(1,), (2,)]
    assert execute(tmp_path) == [False]
    assert store.execute(
        "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'needle'"
    ) == [(2,)]
    assert store.execute(
        "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'needle' ORDER BY rowid"
    ) == [(1,), (2,)]
    assert execute(tmp_path) == [True]


@pytest.mark.parametrize("config", (None, "database: {journal_mode: invalid}\n"))
def test_default_journal_policy_enables_wal(tmp_path, store, config):
    if config is not None:
        (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
    store.execute("PRAGMA journal_mode=DELETE")
    assert execute(tmp_path) == [False]
    assert store.execute("PRAGMA journal_mode") == [("wal",)]


def test_cache_unwritable_does_not_abort_canonical_work(tmp_path, store):
    cache = tmp_path / CACHE
    cache.unlink()
    cache.mkdir()
    store.execute("UPDATE schema_version SET version=32")
    apply(tmp_path)
    assert cache.is_dir()
    assert store.execute("SELECT version FROM schema_version") == [(33,)]


@pytest.mark.parametrize("kind", ["null-active", "delegate", "generation", "title"])
def test_sqlite_fault_does_not_consume_later_open_work(tmp_path, store, kind):
    store.execute("INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0)")
    store.executescript(
        "UPDATE schema_version SET version=32; DELETE FROM state_meta WHERE key='legacy_refusal_repair';"
    )
    if kind == "null-active":
        # Fixture for the historically nullable active column, without substituting a mocked exception.
        store.executescript("""
            DROP TABLE messages;
            CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,
                                  timestamp REAL,tool_calls TEXT,active INT);
            INSERT INTO messages VALUES(1,'s','user','prompt',0,NULL,NULL);
            CREATE TRIGGER fault BEFORE UPDATE OF active ON messages BEGIN SELECT missing_function(); END;
            """)
    elif kind == "delegate":
        store.executescript("""
            INSERT INTO sessions(id,source,started_at,parent_session_id) VALUES ('d','subagent',1,'s');
            CREATE TRIGGER fault BEFORE UPDATE OF model_config ON sessions
                BEGIN SELECT missing_function(); END;
            """)
    elif kind == "generation":
        store.executescript("""
            PRAGMA application_id=0;
            DELETE FROM state_meta WHERE key='db_file_generation';
            CREATE TRIGGER fault BEFORE INSERT ON state_meta WHEN NEW.key='db_file_generation'
                BEGIN SELECT RAISE(ABORT,'generation'); END;
            """)
    else:
        store.executescript("""
            DROP INDEX idx_sessions_title_unique;
            UPDATE sessions SET title='topic';
            INSERT INTO sessions(id,source,started_at,title)
                VALUES ('t','cli',1,'topic'),('u','cli',2,'topic');
            CREATE TRIGGER fault BEFORE UPDATE OF title ON sessions WHEN OLD.id='u'
                BEGIN SELECT RAISE(ABORT,'second title'); END;
            """)
    apply(tmp_path)
    assert store.execute("SELECT version FROM schema_version") == [(33,)]
    if kind == "null-active":
        assert store.execute("SELECT active FROM messages") == [(None,)]
    elif kind == "delegate":
        assert store.execute("SELECT model_config FROM sessions WHERE id='d'") == [(None,)]
    elif kind == "generation":
        assert store.execute("PRAGMA application_id") == [(0,)]
    else:
        assert store.execute("SELECT title FROM sessions ORDER BY id") == [("topic",)] * 3
    # The tagged best-effort title repair does not block the later FTS phases.
    assert store.execute("SELECT name FROM sqlite_master WHERE name='messages_fts_update'") == [
        ("messages_fts_update",),
    ]


def test_failed_uid_chunk_stops_after_prior_committed_batch(tmp_path, store):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES (1,'s','user','one',0),
            (2001,'s','user','second',0);
        UPDATE messages SET message_uid=NULL;
        UPDATE schema_version SET version=32;
        DELETE FROM state_meta
            WHERE key IN ('message_uid_backfill','legacy_refusal_repair','fts_storage_version');
        CREATE TRIGGER fault BEFORE UPDATE OF message_uid ON messages WHEN NEW.id=2001
            BEGIN SELECT RAISE(ABORT,'second UID batch'); END;
        """)
    result = apply(tmp_path)
    assert any(o.message.startswith("S07:") for o in result.owed)
    assert store.execute("SELECT length(message_uid) FROM messages ORDER BY id") == [(32,), (None,)]
    assert store.execute("SELECT version FROM schema_version") == [(32,)]
    assert (
        store.execute(
            "SELECT key FROM state_meta WHERE key IN ('legacy_refusal_repair','fts_storage_version')"
        )
        == []
    )


def test_no_trigram_keeps_partial_view_and_cleans_both_orphans(tmp_path, store):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
        INSERT INTO messages(session_id,role,content,timestamp) VALUES ('s','user','usable',0);
        DROP TABLE messages_fts;
        DROP TABLE messages_fts_trigram;
        DROP VIEW messages_fts_trigram_src;
        DROP TRIGGER messages_fts_trigram_insert;
        DROP TRIGGER messages_fts_trigram_delete;
        DROP TRIGGER messages_fts_trigram_update;
        CREATE TABLE messages_fts_data(id INTEGER PRIMARY KEY,block BLOB);
        CREATE TABLE messages_fts_trigram_data(id INTEGER PRIMARY KEY,block BLOB);
        """)
    migration = fixed(trigram=False)
    assert not apply(tmp_path, migration).owed
    assert store.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'usable'") == [(1,)]
    assert store.execute("SELECT type,name FROM sqlite_master WHERE name GLOB 'messages_fts_trigram*'") == [
        ("view", "messages_fts_trigram_src"),
    ]
    assert not apply(tmp_path, migration).owed


def test_stale_markers_clear_after_index_rebuild(tmp_path, store):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
        INSERT INTO messages(session_id,role,content,timestamp) VALUES ('s','user','needle',0);
        INSERT INTO messages_fts(messages_fts) VALUES('delete-all');
        INSERT INTO state_meta VALUES ('fts_stale','1'),('fts_rebuild_deferral','1');
        CREATE TRIGGER check_stale_clear BEFORE DELETE ON state_meta WHEN OLD.key='fts_stale'
            AND NOT EXISTS (SELECT 1 FROM messages_fts WHERE messages_fts MATCH 'needle')
            BEGIN SELECT RAISE(ABORT,'cleared stale before rebuild'); END;
        """)
    assert not apply(tmp_path).owed
    assert store.execute("SELECT key FROM state_meta WHERE key IN ('fts_stale','fts_rebuild_deferral')") == []

def test_foreign_keys_are_on_inside_ladder(tmp_path, store):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
        INSERT INTO messages(session_id,role,content,timestamp) VALUES ('s','user','prompt',0);
        UPDATE messages SET message_uid=NULL;
        UPDATE schema_version SET version=32;
        DELETE FROM state_meta WHERE key='message_uid_backfill';
        CREATE TRIGGER invalid_child AFTER UPDATE OF message_uid ON messages
            BEGIN INSERT INTO messages(session_id,role,content,timestamp)
                VALUES('absent','user','wrong',1); END;
        """)
    result = apply(tmp_path)
    assert any(o.message.startswith("S07:") for o in result.owed)
    assert store.execute("SELECT session_id,message_uid FROM messages") == [("s", None)]
    assert store.execute("SELECT version FROM schema_version") == [(32,)]


def test_q04_unknown_mode_is_silent_and_does_not_veto_independent_ladder(tmp_path, store, monkeypatch):
    # The optional-WAL probe can fail even though SQL in the rest of the open succeeds.
    monkeypatch.setattr("hermes_upgrade.routines.state_journal_mode.since_0_21_3._probe", lambda *_: "")
    store.execute("PRAGMA journal_mode=DELETE")
    store.execute("UPDATE schema_version SET version=32")
    result = apply(tmp_path)
    assert not result.owed
    assert store.execute("PRAGMA journal_mode") == [("delete",)]
    assert store.execute("SELECT version FROM schema_version") == [(33,)]

def test_cache_hit_does_not_hide_absent_base_table(tmp_path, store):
    cache = tmp_path / CACHE
    blob = json.loads(cache.read_bytes())
    blob["tables"] = {}
    cache.write_text(json.dumps(blob), encoding="utf-8")
    store.execute("DROP TABLE conversation_generations")
    assert execute(tmp_path) == [False]
    assert store.execute("SELECT source,session_key,generation FROM conversation_generations") == []
    assert execute(tmp_path) == [True]

def test_legacy_rebuilds_drop_undeclared_columns_without_notice(tmp_path, store):
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
        DROP TABLE gateway_routing;
        CREATE TABLE gateway_routing(session_key TEXT PRIMARY KEY, entry_json TEXT,
                                     updated_at REAL, custom TEXT);
        INSERT INTO gateway_routing VALUES ('key','{}',1,'user extension');
        DROP TABLE session_model_usage;
        CREATE TABLE session_model_usage(session_id TEXT, model TEXT, custom TEXT,
                                         PRIMARY KEY(session_id,model));
        INSERT INTO session_model_usage VALUES ('s','m','user extension');
        """)
    assert not apply(tmp_path).owed
    for table in ("gateway_routing", "session_model_usage"):
        assert store.execute(f"SELECT name FROM pragma_table_info('{table}') WHERE name='custom'") == []
    assert store.execute("SELECT scope,session_key,entry_json,updated_at FROM gateway_routing") == [
        ("", "key", "{}", 1.0),
    ]
    assert store.execute("SELECT session_id,model,task FROM session_model_usage") == [("s", "m", "")]
