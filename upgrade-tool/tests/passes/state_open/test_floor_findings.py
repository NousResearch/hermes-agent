"""Faults found in the early writable-open review."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from sqlite3 import connect
from unittest.mock import Mock

import harness
import pytest
from test_0_22_1 import crash_then_recover
from test_0_22_6 import _files, _previous
from test_moved import migration
from test_review_regressions import Store
from test_state_open import execute

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.state_open_memory import Memory
from hermes_upgrade.routines import early_search, floor_open, floor_search
from hermes_upgrade.routines.sessions_duplicate_titles import since_0_20_0 as duplicate
from hermes_upgrade.routines.state_title_unique import since_0_20_0 as unique


def _run(root, target, **evidence):
    install = discover(root)
    return run(
        install,
        [migration(_previous(target), target)],
        reporter=Mock(spec=Reporter),
        evidence=replace(detect(install), **evidence),
    )


@pytest.mark.parametrize("target", RELEASES[1 : RELEASES.index("0.21.3") + 1])
@pytest.mark.parametrize("bad", [b"\0" * 4096, b"", b"not sqlite"], ids=["nul", "empty", "arbitrary"])
@pytest.mark.parametrize("profile", [False, True], ids=["root", "profile"])
def test_early_header_quarantine(tmp_path, target, bad, profile):
    member = tmp_path / "profiles" / "broken" if profile else tmp_path
    member.mkdir(parents=True, exist_ok=True)
    path = member / "state.db"
    path.write_bytes(bad)
    before = _files(member)
    expanded = target in ("0.21.2", "0.21.3")
    zero_prefix = not any(bad[:100])
    quarantine = expanded or (zero_prefix and (bool(bad) or target in ("0.21.0", "0.21.1")))
    if not quarantine and bad:
        if profile:
            assert [(o.home, o.kind) for o in _run(tmp_path, target).owed] == [("profile:broken", "held")]
        else:
            with pytest.raises(MigrationRolledBackError, match=r"Q01: Cannot open headerless state\.db"):
                _run(tmp_path, target)
        assert _files(member) == before
        return

    if quarantine:
        (member / "state.db-wal").write_bytes(b"old wal")
        (member / "state.db-shm").write_bytes(b"old shm")
    entries = _run(tmp_path, target).owed
    backups = list(member.glob("state.db.*.bak"))
    if quarantine:
        backup, = backups
        assert backup.name.startswith(f"state.db.{'zeroed' if zero_prefix else 'notadb'}-")
        assert backup.read_bytes() == bad
        assert backup.with_name(backup.name + "-wal").read_bytes() == b"old wal"
        assert backup.with_name(backup.name + "-shm").read_bytes() == b"old shm"
        entry, = entries
        assert (entry.home, entry.kind) == ("profile:broken" if profile else "root", "damaged")
        assert entry.message.startswith("Q01:") and backup.name in entry.message
    else:
        assert not backups and not entries
    stamp = 25 if target == "0.20.1" else 30 if target in ("0.21.1", "0.21.2", "0.21.3") else 26
    assert Store(path).execute("SELECT version FROM schema_version") == [(stamp,)]
    assert Store(path).execute("SELECT count(*) FROM sessions") == [(0,)]
    assert not _run(tmp_path, target).owed


@pytest.mark.parametrize("target", ["0.20.1", "0.20.6", "0.21.0", "0.21.1", "0.21.2", "0.21.3"])
def test_unknown_search_payload_is_preserved(tmp_path, target):
    assert execute(tmp_path, migration(_previous(target), target)) == [False]
    path = tmp_path / "state.db"
    with closing(connect(path, autocommit=True)) as db:
        db.execute("DROP TABLE messages_fts")
        db.execute("CREATE TABLE messages_fts(payload BLOB,tool_name TEXT)")
        db.execute("INSERT INTO messages_fts VALUES (x'00FF','private')")
        db.execute("INSERT INTO state_meta VALUES ('fts_stale','1')")
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    result = _run(tmp_path, target)
    assert [entry.message.split(":", 1)[0] for entry in result.owed] == ["F04"]
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before
    assert Store(path).execute("SELECT * FROM messages_fts") == [(b"\x00\xff", "private")]


@pytest.mark.parametrize(
    "sql,object_name",
    [
        ("CREATE TABLE messages_fts_content(secret TEXT)", "messages_fts_content"),
        (
            "CREATE TRIGGER messages_fts_cjk_insert AFTER INSERT ON messages BEGIN SELECT 1; END",
            "messages_fts_cjk_insert",
        ),
        ("CREATE VIEW messages_fts_trigram_src AS SELECT 1 AS secret", "messages_fts_trigram_src"),
    ],
)
def test_collision_classes_prevent_any_detach(tmp_path, sql, object_name):
    target = "0.20.1"
    execute(tmp_path, migration(_previous(target), target))
    path = tmp_path / "state.db"
    with closing(connect(path, autocommit=True)) as db:
        if object_name == "messages_fts_trigram_src":
            db.execute("DROP VIEW messages_fts_trigram_src")
        db.execute(sql)
        db.execute("INSERT INTO state_meta VALUES ('fts_stale','1')")
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    assert [entry.message.split(":", 1)[0] for entry in _run(tmp_path, target).owed] == ["F04"]
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before


@pytest.mark.parametrize("target", ["0.21.1", "0.21.2", "0.21.3"])
def test_full_rebuild_restamps_tool_threshold(tmp_path, target):
    execute(tmp_path, migration(_previous(target), target))
    with closing(connect(tmp_path / "state.db", autocommit=True)) as db:
        db.execute("INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0)")
        db.execute("DROP TRIGGER messages_fts_insert")
        db.execute(
            "INSERT INTO messages(id,session_id,role,content,timestamp) VALUES (10,'s','tool',?,1)",
            ("word " * 1800 + " oldsuffix",),
        )
    assert not _run(tmp_path, target).owed
    with closing(connect(tmp_path / "state.db", autocommit=True)) as db:
        assert db.execute(
            "SELECT value FROM state_meta WHERE key='fts_tool_full_content_high_water'"
        ).fetchone() == ("10",)
        db.execute("UPDATE messages SET content=? WHERE id=10", ("word " * 1800 + " newsuffix",))
        sql = "SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?"
        assert db.execute(sql, ("oldsuffix",)).fetchall() == []
        assert db.execute(sql, ("newsuffix",)).fetchall() == [(10,)]
        db.execute("DELETE FROM messages WHERE id=10")
        assert db.execute(sql, ("newsuffix",)).fetchall() == []
        db.execute("INSERT INTO messages_fts(messages_fts, rank) VALUES ('integrity-check',1)")


@pytest.mark.parametrize("target", ["0.21.2", "0.21.3"])
def test_repair_same_named_display_trigger_without_replacing_user_trigger(tmp_path, target):
    root = harness.stage(f"fresh-{target}", target, tmp_path)
    db = Store(root / "state.db")
    stock = "SELECT sql FROM sqlite_schema WHERE name='messages_display_identity_update'"
    user = "SELECT sql FROM sqlite_schema WHERE name='user_display'"
    expected = db.execute(stock)
    db.executescript("""
        DROP TRIGGER messages_display_identity_update;
        CREATE TRIGGER messages_display_identity_update AFTER UPDATE OF content ON messages
            BEGIN SELECT 1; END;
        CREATE TRIGGER user_display AFTER UPDATE ON messages BEGIN SELECT 2; END;
    """)
    original_user = db.execute(user)
    assert execute(root, migration(_previous(target), target)) == [False]
    assert db.execute(stock) == expected
    assert db.execute(user) == original_user
    assert execute(root, migration(_previous(target), target)) == [True]


@pytest.mark.parametrize("target", ["0.20.1", "0.20.2", "0.21.0"])
@pytest.mark.parametrize("profile", [False, True])
def test_fatal_seed_keeps_declaration_and_stops_open(tmp_path, target, profile):
    root = tmp_path / "home"
    member = root / "profiles/fixture" if profile else root
    member.mkdir(parents=True)
    store = Store(member / "state.db")
    store.executescript("""
        CREATE TABLE schema_version(version INTEGER NOT NULL);
        CREATE TRIGGER reject_seed BEFORE INSERT ON schema_version BEGIN SELECT RAISE(ABORT,'seed'); END;
    """)
    # Detection holds an unstamped store with a user's trigger; this is the opener's own answer to it.
    assert detect(discover(root)).unrecognised
    report = _run(root, target, unrecognised=())
    assert len(report.owed) == 1 and "Q01:" in report.owed[0].message
    assert store.execute("SELECT version FROM schema_version") == []
    assert store.execute("SELECT name FROM sqlite_schema WHERE name='messages'") == [("messages",)]
    assert store.execute("SELECT name FROM sqlite_schema WHERE name='messages_fts'") == []
    if profile:
        assert Store(root / "state.db").execute("SELECT version FROM schema_version") == [
            (25 if target == "0.20.1" else 26,)
        ]


def test_fatal_26_advance_keeps_additive_work(tmp_path):
    root = harness.stage("fresh-0.20.1", "0.20.1", tmp_path)
    store = Store(root / "state.db")
    store.execute(
        "CREATE TRIGGER reject_stamp BEFORE UPDATE ON schema_version BEGIN SELECT RAISE(ABORT,'stamp'); END"
    )
    report = _run(root, "0.20.2")
    assert len(report.owed) == 1 and "Q01:" in report.owed[0].message
    assert store.execute("SELECT name FROM pragma_table_info('sessions') WHERE name='hidden'") == [
        ("hidden",)
    ]
    assert store.execute("SELECT version FROM schema_version") == [(25,)]


def test_first_seed_is_26_even_when_the_rest_of_open_stops(tmp_path):
    with closing(connect(tmp_path / "seed.db", autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE schema_version(version INTEGER);
            CREATE TABLE got_version(value INTEGER);
            CREATE TRIGGER record_seed AFTER INSERT ON schema_version
                BEGIN INSERT INTO got_version VALUES (new.version); END;
            CREATE TRIGGER reject_second_stamp BEFORE UPDATE ON schema_version
                BEGIN SELECT RAISE(ABORT,'wrong second stamp'); END;
        """)
        state = PassState("0.20.2", Mock(), "state.db", Memory(None), Mock())
        floor_open.fresh_26(db, state)
        floor_open.advance_26(db, state)
        assert db.execute("SELECT value FROM got_version").fetchall() == [(26,)]
        assert db.execute("SELECT version FROM schema_version").fetchall() == [(26,)]


def test_stale_stock_index_rebuilds_and_clears_deferral(tmp_path):
    target = "0.21.2"
    execute(tmp_path, migration(_previous(target), target))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES (10,'s','user','stockneedle',1);
        INSERT INTO state_meta VALUES ('fts_stale','1'),('fts_rebuild_deferral','4');
        INSERT INTO messages_fts(messages_fts) VALUES ('delete-all');
    """)
    assert not _run(tmp_path, target).owed
    assert store.execute("SELECT key FROM state_meta WHERE key IN ('fts_stale','fts_rebuild_deferral')") == []
    assert store.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'stockneedle'") == [(10,)]
    assert execute(tmp_path, migration(_previous(target), target)) == [True]


def test_failed_duplicate_update_does_not_retry_index(tmp_path):
    with closing(connect(tmp_path / "title.db", autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE sessions(id TEXT, title TEXT);
            INSERT INTO sessions VALUES ('a','duplicate'),('b','duplicate');
            CREATE TRIGGER refuse BEFORE UPDATE ON sessions BEGIN SELECT RAISE(ABORT,'no'); END;
        """)
        queries = []
        db.set_trace_callback(queries.append)
        state = PassState("0.20.1", Mock(), "state.db", Memory(25), Mock())
        unique.run_attempt(db, state)
        duplicate.run(db, state)
        unique.run_retry(db, state)
        assert len([sql for sql in queries if sql.startswith("CREATE UNIQUE INDEX")]) == 1
        assert db.execute("SELECT title FROM sessions").fetchall() == [("duplicate",), ("duplicate",)]


def test_floor_duplicate_title_keeps_greatest_rowid_not_latest_timestamp(tmp_path):
    target = "0.20.1"
    move = migration(_previous(target), target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        DROP INDEX idx_sessions_title_unique;
        INSERT INTO sessions(rowid,id,source,started_at,title) VALUES
            (7,'newest','cli',90,'dup'),(21,'oldest','cli',10,'dup'),(11,'middle','cli',50,'dup');
    """)
    assert not _run(tmp_path, target).owed
    # v2026.8.13:hermes_state_schema.py:1154-1163 clears titles having a larger matching rowid.
    assert store.execute("SELECT id,title FROM sessions ORDER BY rowid") == [
        ("newest", None), ("middle", None), ("oldest", "dup"),
    ]


def test_early_terminal_sweep_includes_high_water_plus_1000(tmp_path):
    target = "0.21.1"
    execute(tmp_path, migration(_previous(target), target))
    path = tmp_path / "state.db"
    with closing(connect(path, autocommit=True)) as db:
        db.executescript("""
            INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
            INSERT INTO messages(id,session_id,role,content,timestamp) VALUES
                (2000,'s','user','sweepinside',1),(2001,'s','user','sweepoutside',2);
            INSERT INTO messages_fts(messages_fts) VALUES('delete-all');
            INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('delete-all');
            INSERT INTO state_meta VALUES ('fts_rebuild_high_water','1000'),('fts_rebuild_progress','1000');
        """)
        state = PassState(target, Mock(), "state.db", Memory(30), Mock())
        early_search.finish(db, state)
        # v2026.9.7:hermes_state_search.py:208-230,254-265: (hw - 1000, hw + 1000].
        for family in ("messages_fts", "messages_fts_trigram"):
            assert db.execute(f"SELECT id FROM {family}_docsize ORDER BY id").fetchall() == [(2000,)]


@pytest.mark.parametrize("failure", ["chunk", "finish"])
def test_early_claim_commits_only_first_window_before_fault(tmp_path, failure):
    target = "0.21.1"
    execute(tmp_path, migration(_previous(target), target))
    with closing(connect(tmp_path / "state.db", autocommit=True)) as db:
        db.executescript("""
            INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
            INSERT INTO state_meta VALUES ('fts_rebuild_high_water','1000'),('fts_rebuild_progress','0');
            INSERT INTO messages(id,session_id,role,content,timestamp) VALUES
                (499,'s','user','firstwindow',1),(501,'s','user','secondwindow',2);
        """)
        if failure == "chunk":
            # Missing function fails statement preparation; deny only the second claim instead.
            writes = 0

            def fail_second(sql):
                nonlocal writes
                if sql.startswith("SAVEPOINT"):
                    writes += 1
                    if writes == 2:
                        db.set_authorizer(
                            lambda op, *_: sqlite3.SQLITE_DENY if op == sqlite3.SQLITE_UPDATE else 0
                        )

            db.set_trace_callback(fail_second)
        else:
            db.execute(
                "CREATE TRIGGER refuse BEFORE DELETE ON state_meta BEGIN SELECT RAISE(ABORT,'no'); END"
            )
        state = PassState(target, Mock(), "state.db", Memory(30), Mock())
        with pytest.raises(StopMember):
            early_search.finish(db, state)
        db.set_authorizer(None)
        expected = "500" if failure == "chunk" else "1000"
        assert db.execute("SELECT value FROM state_meta WHERE key='fts_rebuild_progress'").fetchone() == (
            expected,
        )
        assert db.execute("SELECT id FROM messages_fts_docsize ORDER BY id").fetchall() == (
            [(499,)] if failure == "chunk" else [(499,), (501,)]
        )


def test_narrowed_trigger_with_broad_phrase_in_body_is_not_broad():
    assert not floor_search._needs_narrowing(
        "CREATE TRIGGER t AFTER UPDATE OF content ON messages BEGIN SELECT 'AFTER UPDATE ON messages '; END"
    )


def test_native_narrowing_quarantines_before_escaping_sql_failure(tmp_path):
    target = "0.20.1"
    execute(tmp_path, migration(_previous(target), target))
    with closing(connect(tmp_path / "state.db", autocommit=True)) as db:
        # Model only the presence of the native table; never load the tokenizer.
        db.executescript("""
            CREATE TABLE messages_fts_cjk(content);
            CREATE TRIGGER messages_fts_cjk_update AFTER UPDATE ON messages BEGIN SELECT 1; END;
            CREATE TRIGGER messages_fts_cjk_insert AFTER INSERT ON messages BEGIN SELECT 1; END;
        """)

        def deny_native_detach(op, name, *_):
            if op == sqlite3.SQLITE_DROP_TRIGGER and name == "messages_fts_cjk_insert":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(deny_native_detach)
        ctx = Mock()
        state = PassState(target, Mock(), "state.db", Memory(25), ctx)
        with pytest.raises(StopMember):
            floor_search.narrow(db, state)
        db.set_authorizer(None)
        assert db.execute("SELECT value FROM state_meta WHERE key='fts_cjk_stale'").fetchall() == [("1",)]
        assert db.execute(
            "SELECT name FROM sqlite_schema "
            "WHERE name IN ('messages_fts_cjk_update','messages_fts_cjk_insert')"
        ).fetchall() == [("messages_fts_cjk_insert",)]
        ctx.owe.assert_called_once()
        assert ctx.owe.call_args.args[1].startswith("F04:")


def test_211_rung_rebuilds_old_postings_before_version_30(tmp_path):
    root = harness.stage("fresh-0.21.1", "0.21.1", tmp_path)
    store = Store(root / "state.db")
    store.executescript("""
        UPDATE schema_version SET version=26;
        INSERT INTO sessions(id,source,started_at,model_config) VALUES
            ('cli','cli',0,'{}'),('cron','cron',0,'{}'),('child','cli',0,'{"_delegate_from":"cli"}');
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES
            (1,'cli','user','common alpha',0),
            (2,'cron','user','common beta',0),
            (3,'child','user','common gamma',0);
        DROP VIEW messages_fts_trigram_src;
    """)
    # The named source is deliberately old for this rung; use the v1 released view body.
    store.execute("""CREATE VIEW messages_fts_trigram_src AS
        SELECT id, role, content, tool_name, tool_calls
        FROM messages
        WHERE role <> 'tool'""")
    store.execute("INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES ('rebuild')")
    hits = "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'common' ORDER BY rowid"
    assert store.execute(hits) == [(1,), (2,), (3,)]
    assert not _run(root, "0.21.1").owed
    assert store.execute(hits) == [(1,)]
    assert store.execute("SELECT version FROM schema_version") == [(30,)]
    store.execute("INSERT INTO messages_fts_trigram(messages_fts_trigram,rank) VALUES ('integrity-check',1)")


@pytest.mark.parametrize("target", ["0.21.1", "0.21.3"])
def test_unknown_search_collision_blocks_pending_rung_30(tmp_path, target):
    execute(tmp_path, migration(_previous(target), target))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        UPDATE schema_version SET version=29;
        CREATE TABLE messages_fts_cjk(secret BLOB);
        INSERT INTO messages_fts_cjk VALUES(x'00ff');
    """)
    before = _files(tmp_path)
    assert [entry.message.split(":", 1)[0] for entry in _run(tmp_path, target).owed] == ["F04"]
    assert store.execute("SELECT version FROM schema_version") == [(29,)]
    assert store.execute("SELECT secret FROM messages_fts_cjk") == [(b"\x00\xff",)]
    assert _files(tmp_path) == before
    store.execute("DROP TABLE messages_fts_cjk")
    assert not _run(tmp_path, target).owed
    assert store.execute("SELECT version FROM schema_version") == [(30,)]


@pytest.mark.parametrize("target", ["0.21.1", "0.21.3"])
def test_trigger_gap_restamp_then_next_rung_does_not_repeat_trigram(tmp_path, target):
    execute(tmp_path, migration(_previous(target), target))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        DROP TRIGGER messages_fts_insert;
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(10,'s','user','common token',0);
    """)
    assert not _run(tmp_path, target).owed
    # Full gap repair clears a frontier; a subsequent genuine claim exercises the F07 worker gate.
    store.executescript("""
        UPDATE schema_version SET version=29;
        INSERT INTO state_meta VALUES('fts_rebuild_high_water','20'),('fts_rebuild_progress','10');
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(15,'s','user','common other',0);
    """)
    assert store.execute("SELECT id FROM messages_fts_trigram_docsize") == [(10,)]
    assert not _run(tmp_path, target).owed
    assert store.execute("SELECT version FROM schema_version") == [(30,)]
    assert store.execute(
        "SELECT value FROM state_meta WHERE key='fts_tool_full_content_high_water'"
    ) == [("10",)]
    assert store.execute("SELECT key FROM state_meta WHERE key LIKE 'fts_rebuild_%'") == []
    for family in ("messages_fts", "messages_fts_trigram"):
        assert store.execute(f"SELECT rowid FROM {family} WHERE {family} MATCH 'common' ORDER BY rowid") == [
            (10,), (15,),
        ]
        store.execute(f"INSERT INTO {family}({family},rank) VALUES('integrity-check',1)")


@pytest.mark.parametrize("target", ["0.20.2", "0.21.1", "0.21.3"])
def test_early_crash_commit_intent_recovers(tmp_path, target):
    before = _previous(target)
    lineage = f"fresh-{before}"
    root = harness.stage(lineage, before, tmp_path)
    crash_then_recover(root, before, target)
    harness.assert_owned_matches(
        root,
        lineage,
        target,
        owned=[
            harness.Owned("cache/schema_columns.json"),
            harness.Owned("state.db", tables=["schema_version"]),
        ],
    )
    files = _files(root)
    assert all(execute(root, migration(before, target)))
    assert _files(root) == files


@pytest.mark.parametrize(
    ("target", "later"),
    [(target, later) for i, target in enumerate(RELEASES[1:], 1) if i <= RELEASES.index("0.21.3")
     for later in RELEASES[i + 1 :]],
)
def test_upward_targets_skip_later_store(tmp_path, target, later):
    root = harness.stage("0.20.0", later, tmp_path)
    files = _files(root)
    assert all(execute(root, migration(_previous(target), target)))
    assert _files(root) == files
