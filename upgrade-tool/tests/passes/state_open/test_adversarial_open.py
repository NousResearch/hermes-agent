"""Damaged and interrupted stores not represented by settled golden pairs."""

import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from harness import CATALOGUE
from test_review_regressions import Store
from test_state_open import CACHE, ONLY, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.state_open import BINDING, HOLDS, VARIANTS


def migration(target):
    return Migration(RELEASES[RELEASES.index(target) - 1], target, ONLY.steps(target), holds=HOLDS[target])


def assert_fts_integrity(path):
    with closing(sqlite3.connect(path)) as db:
        for name in ("messages_fts", "messages_fts_trigram"):
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name=? AND type='table'", (name,)).fetchone():
                db.execute(f"INSERT INTO {name}({name},rank) VALUES('integrity-check',1)")


@pytest.mark.parametrize("target", ("0.21.1", "0.21.2", "0.21.3", "0.22.3", "0.22.6", "1.0.2"))
@pytest.mark.parametrize("run_rung", (True, False))
def test_claim_keeps_word_worker_but_does_not_repeat_trigram_rebuild(tmp_path, target, run_rung):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    # Tagged rung 30 rebuilds T from the whole source. The offline worker still owes W, the
    # terminal sweep, and the cleanup. With a current stamp it owes both families instead.
    # v2026.9.7 schema:327-353/search:254-326; v0.22.5 search:348-363;
    # v1.0.2 _schema.py:494-520 and admin/_maintenance.py:180-245.
    if run_rung:
        store.execute("UPDATE schema_version SET version=29")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',1);
        INSERT INTO state_meta VALUES('fts_rebuild_high_water','4'),('fts_rebuild_progress','0');
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(3,'s','user','common token',1);
    """)
    assert store.execute("SELECT id FROM messages_fts_docsize") == []
    assert store.execute("SELECT id FROM messages_fts_trigram_docsize") == []
    assert execute(tmp_path, move) == [False]
    assert store.execute("SELECT key FROM state_meta WHERE key LIKE 'fts_rebuild_%'") == []
    assert store.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'common'") == [(3,)]
    assert store.execute(
        "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'common'"
    ) == [(3,)]
    assert_fts_integrity(store.path)
    assert execute(tmp_path, move) == [True]


def link_cache(root):
    old = root / CACHE
    other = old.with_name("other.json")
    old.rename(other)
    try:
        old.symlink_to(other.name)
    except (OSError, NotImplementedError):
        pytest.skip("requires symlink support")
    return old, other


def file_identity(path):
    st = path.stat()
    return path.read_bytes(), st.st_ino, st.st_mode, st.st_mtime_ns


@pytest.mark.parametrize("mask", (0o027, 0o077, 0o002))
@pytest.mark.parametrize("parent", ("new", "existing", "link"))
@pytest.mark.parametrize("target", ("0.22.6", "0.23.0", "0.23.2", "0.23.3", "1.0.2"))
def test_cache_parent_respects_creation_umask(tmp_path, target, parent, mask):
    machine = replace(Machine.current(), umask=mask)
    if not machine.platform.posix_modes:
        pytest.skip("requires POSIX modes")
    path = tmp_path / "cache"
    if parent == "existing":
        path.mkdir()
        path.chmod(0o711)
    elif parent == "link":
        sibling = tmp_path / "sibling"
        sibling.mkdir()
        sibling.chmod(0o711)
        try:
            path.symlink_to(sibling.name, target_is_directory=True)
        except OSError:
            pytest.skip("requires symlink support")
    registry = Registry(
        plan.PLANS, plan.PASSES, {"state-open": replace(BINDING, machine=machine)}, VARIANTS, **CATALOGUE,
    )
    move = replace(migration(target), steps=registry.steps(target))
    # v0.23.0 schema:763-769 and v0.23.3 _schema.py:832-839 use default mkdir then mkstemp.
    assert execute(tmp_path, move) == [False]
    assert stat.S_IMODE(path.stat().st_mode) == (0o777 & ~mask if parent == "new" else 0o711)
    assert path.is_symlink() == (parent == "link")
    assert stat.S_IMODE((tmp_path / CACHE).stat().st_mode) == 0o600


def test_cache_replaces_leaf_link_not_sibling(tmp_path):
    execute(tmp_path, migration("0.23.2"))
    cache, other = link_cache(tmp_path)
    before = file_identity(other)
    # v0.23.3:persistence/sqlite/_schema.py:832-839 replaces the directory entry.
    assert execute(tmp_path, migration("0.23.3")) == [False]
    assert cache.is_file() and not cache.is_symlink()
    assert cache.read_bytes() != before[0]
    assert file_identity(other) == before
    assert execute(tmp_path, migration("0.23.3")) == [True]


@pytest.mark.parametrize("linked", (False, True))
def test_partial_cache_write_is_discarded_without_stopping_database_open(tmp_path, monkeypatch, linked):
    execute(tmp_path, migration("0.23.2"))
    cache, original = link_cache(tmp_path) if linked else (tmp_path / CACHE, tmp_path / CACHE)
    before = file_identity(original)
    store = Store(tmp_path / "state.db")
    store.execute("ALTER TABLE sessions DROP COLUMN profile_name")
    original_write = View.write_bytes

    def fail_write(view, rel, data):
        if rel == CACHE or rel.startswith(f"{CACHE}.upgrade-"):
            (view.writable(rel) if view.exists(rel) else view.create(rel)).write_bytes(b"{")
            raise OSError("partial optional cache write")
        return original_write(view, rel, data)

    monkeypatch.setattr(View, "write_bytes", fail_write)
    # The tagged best-effort temp writer never replaces the destination on this failure.
    assert execute(tmp_path, migration("0.23.3")) == [False]
    assert store.execute("SELECT profile_name FROM sessions") == []
    assert file_identity(original) == before
    assert cache.is_symlink() == linked


def test_cache_link_replacement_recovers_after_link_is_removed(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    execute(root, migration("0.23.2"))
    cache, other = link_cache(root)
    before = file_identity(other)
    gold = tmp_path / "gold"
    shutil.copytree(root, gold, symlinks=True)
    execute(gold, migration("0.23.3"))
    journal = (gold / ".upgrade/journal.jsonl").read_text(encoding="utf-8").splitlines()
    intent = [row for line in journal if (row := json.loads(line))["type"] == "COMMIT_INTENT"][-1]
    delete = next(i for i, op in enumerate(intent["data"]["operations"])
                  if op["rel"] == CACHE and op["kind"] == "DELETE")
    child = subprocess.run(
        [sys.executable, "-c",
         "from test_adversarial_open import *; execute(Path(sys.argv[1]), migration('0.23.3'))", str(root)],
        cwd=Path(__file__).parent,
        env=os.environ | {
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": str(delete),
        },
        capture_output=True, check=False, timeout=30,
    )
    assert child.returncode == 70, child.stderr
    assert not cache.exists() and not cache.is_symlink()
    report = recover(discover(root), reporter=Mock(spec=Reporter))
    assert report and report.outcome == "completed"
    assert not cache.is_symlink() and cache.read_bytes() == (gold / CACHE).read_bytes()
    assert file_identity(other) == before
    assert sorted(p.name for p in cache.parent.iterdir()) == ["other.json", "schema_columns.json"]


@pytest.mark.parametrize(("target", "other"), [("0.22.3", "35"), ("0.23.6", "35"), ("0.23.6", "'33x'")])
def test_ambiguous_schema_version_holds_before_any_write(tmp_path, target, other):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    prior = 31 if target == "0.22.3" else 33
    store.execute(f"UPDATE schema_version SET version={prior}")
    store.execute(f"INSERT INTO schema_version VALUES ({other})")
    before = file_identity(store.path)
    (tmp_path / CACHE).unlink()
    install = discover(tmp_path)
    # The release reads the first row and then updates the whole table (v0.23.6 _schema.py
    # :1143,1335-1336); catalogue state-schema.md:218 expressly withholds ambiguous stores.
    with pytest.raises(MigrationRolledBackError, match=r"state.db.*(?:ambiguous|invalid).*(?:version)"):
        run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    assert file_identity(store.path) == before
    assert not (tmp_path / CACHE).exists()


def test_ambiguous_root_stamp_refuses_pair_with_healthy_profile(tmp_path):
    previous = migration("0.22.2")
    execute(tmp_path, previous)
    profile = tmp_path / "profiles" / "healthy"
    profile.mkdir(parents=True)
    shutil.copy2(tmp_path / "state.db", profile / "state.db")
    root_store = Store(tmp_path / "state.db")
    profile_store = Store(profile / "state.db")
    root_store.execute("INSERT INTO schema_version VALUES(33)")
    root_before = file_identity(root_store.path)
    profile_before = file_identity(profile_store.path)
    move = migration("0.22.1")
    install = discover(tmp_path)
    with pytest.raises(MigrationRolledBackError, match=r"root: Q01: state\.db:.*Nothing was changed\."):
        run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    assert file_identity(root_store.path) == root_before
    assert file_identity(profile_store.path) == profile_before
    ledger = "SELECT name FROM sqlite_schema WHERE name='worker_receipts'"
    assert profile_store.execute(ledger) == []
    root_store.execute("DELETE FROM schema_version WHERE version=33")
    assert execute(tmp_path, move) == [False, False]
    assert profile_store.execute(ledger) == [("worker_receipts",)]


@pytest.mark.parametrize("target", ("0.22.3", "0.23.0", "1.0.2"))
def test_failed_bootstrap_cleanup_retains_both_frontier_keys(tmp_path, target):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',1);
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(1,'s','user','remember',1);
        DROP TRIGGER messages_fts_insert;
        INSERT INTO state_meta VALUES('fts_rebuild_high_water','1'),('fts_rebuild_progress','0');
        CREATE TRIGGER reject_progress_delete BEFORE DELETE ON state_meta
        WHEN OLD.key='fts_rebuild_progress' BEGIN SELECT RAISE(ABORT,'keep progress'); END;
    """)
    install = discover(tmp_path)
    result = run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    assert [(o.kind, o.message.split(':')[0]) for o in result.owed] == [("damaged", "F04")]
    # v0.23.0:hermes_state_schema.py:144-147,454-467: a failed IN-delete retains both
    # keys; the preceding synchronous rebuild statements have already committed.
    assert store.execute("SELECT key,value FROM state_meta WHERE key LIKE 'fts_rebuild_%' ORDER BY key") == [
        ("fts_rebuild_high_water", "1"), ("fts_rebuild_progress", "0"),
    ]
    assert store.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'remember'") == [(1,)]
    assert_fts_integrity(store.path)


@pytest.mark.parametrize("fail_retry", (False, True))
def test_title_repair_rollback_does_not_veto_independent_publication(tmp_path, fail_retry):
    move = migration("0.23.0")
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        DROP INDEX idx_sessions_title_unique;
        INSERT INTO sessions(id,source,started_at,title,title_source)
        VALUES('a','cli',1,'duplicate',NULL),('b','cli',2,'duplicate','user'),('c','cli',3,'duplicate','user');
        DELETE FROM state_meta WHERE key IN ('fts_storage_version','db_file_generation');
        PRAGMA application_id=0;
    """)
    if fail_retry:
        store.execute("""CREATE TRIGGER reintroduce AFTER UPDATE OF title ON sessions
                         WHEN NEW.id='c' BEGIN INSERT INTO sessions(id,source,started_at,title)
                         VALUES('d','cli',4,'duplicate'); END""")
    else:
        store.execute("""CREATE TRIGGER reject_title BEFORE UPDATE OF title ON sessions
                         WHEN NEW.id='c' BEGIN SELECT RAISE(ABORT,'unchanged'); END""")
    install = discover(tmp_path)
    result = run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    # v0.23.0:hermes_state_schema.py:1210-1246 catches after rolling back the title savepoint.
    assert len(result.owed) == 1 and "IntegrityError" in result.owed[0].message
    assert store.execute("SELECT id,title FROM sessions ORDER BY id") == [(s, "duplicate") for s in "abc"]
    assert store.execute("SELECT value FROM state_meta WHERE key='fts_storage_version'") == [("3",)]
    assert store.execute("SELECT key FROM state_meta WHERE key='db_file_generation'") == [
        ("db_file_generation",),
    ]
    assert_fts_integrity(store.path)


def test_title_collision_keeps_oldest_manual_and_increments_suffix(tmp_path):
    move = migration("0.21.6")
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        DROP INDEX idx_sessions_title_unique;
        INSERT INTO sessions(id,source,started_at,title,title_source) VALUES
            ('new','cli',3,'topic','user'), ('null','cli',1,'topic',NULL),
            ('middle','cli',2,'topic','user'), ('numbered','cli',4,'topic #5','user'),
            ('derived','cli',5,'topic','llm');
    """)
    # v0.21.6:hermes_state_titles.py:20-46 and hermes_state_schema.py:1172-1209.
    assert execute(tmp_path, move) == [False]
    assert store.execute("SELECT id,title,title_source FROM sessions ORDER BY started_at") == [
        ("null", "topic", None), ("middle", "topic #6", "user"), ("new", "topic #7", "user"),
        ("numbered", "topic #5", "user"), ("derived", None, "llm"),
    ]
    assert store.execute("SELECT name FROM sqlite_schema WHERE name='idx_sessions_title_unique'") == [
        ("idx_sessions_title_unique",),
    ]
    assert execute(tmp_path, move) == [True]


@pytest.mark.parametrize("workspace", ("default", "pin", "board"))
@pytest.mark.parametrize("target", ("0.23.1", "1.0.2"))
@pytest.mark.parametrize("receipt", (None, "0", "1"))
def test_refusal_keeps_unresolved_worker_progress(tmp_path, target, receipt, workspace):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    prefix = str(tmp_path / {
        "default": "kanban/workspaces", "pin": "pinned-ws", "board": "kanban/boards/my-board/workspaces",
    }[workspace])
    if workspace == "pin":
        (tmp_path / ".env").write_text(f'HERMES_KANBAN_WORKSPACES_ROOT="{prefix}"\n')
    with closing(sqlite3.connect(store.path, autocommit=True)) as db:
        db.execute("INSERT INTO sessions(id,source,started_at,cwd) VALUES('worker','cli',0,?)",
                   (f"{prefix}/task-123",))
        receipt_key = f"kanban_worker_source_retagged:{prefix}"
        if receipt is not None:
            db.execute("INSERT INTO state_meta VALUES(?,?)", (receipt_key, receipt))
        db.executescript("""
            INSERT INTO sessions(id,source,started_at,cwd) VALUES('chat','cli',0,'/ordinary');
            INSERT INTO messages(session_id,role,content,timestamp,display_kind,display_metadata) VALUES
                ('worker','user','task request',1,NULL,'{"retain":"worker"}'),
                ('worker','assistant','',2,'failed_turn',
                    '{"error_surface":{"code":"content_policy_blocked"}}'),
                ('chat','user','ordinary request',1,NULL,'{"retain":"chat"}'),
                ('chat','assistant','',2,'failed_turn','{"error_surface":{"code":"content_policy_blocked"}}');
            DELETE FROM state_meta WHERE key='legacy_refusal_repair';
        """)
    # The offline S01 barrier (state-backfills.md:85,237,247) applies only without exact receipt '1'.
    assert execute(tmp_path, move) == [False]
    fixed = receipt == "1"
    assert store.execute("SELECT id,source,rewind_count FROM sessions ORDER BY id") == [
        ("chat", "cli", 1), ("worker", "cli", int(fixed)),
    ]
    worker_rows = store.execute(
        "SELECT active,display_kind FROM messages WHERE session_id='worker' ORDER BY id"
    )
    assert worker_rows == (
        [(0, "content_refused"), (0, "failed_turn")] if fixed else [(1, None), (1, "failed_turn")]
    )
    chat = store.execute("SELECT active,display_kind,display_metadata FROM messages WHERE id=3")[0]
    assert chat[:2] == (0, "content_refused")
    assert json.loads(chat[2]) == {
        "retain": "chat",
        "content_refused": {
            "notice": "This message was refused by the model's safety filter — try a different query.",
        },
    }
    progress = dict(store.execute("SELECT key,value FROM state_meta WHERE key LIKE 'legacy_refusal_repair%'"))
    assert progress == ({"legacy_refusal_repair": "1"} if fixed else {
        "legacy_refusal_repair_pending": '["worker"]',
        "legacy_refusal_repair_scanned": "1",
        "legacy_refusal_repair_session_cursor": "worker",
    })
    before = file_identity(store.path)
    assert execute(tmp_path, move) == [True]
    assert file_identity(store.path) == before
    if not fixed:
        # The retained queue must be consumed if a genuine receipt subsequently appears.
        with closing(sqlite3.connect(store.path, autocommit=True)) as db:
            db.execute("INSERT OR REPLACE INTO state_meta VALUES(?, '1')", (receipt_key,))
        assert execute(tmp_path, move) == [False]
        assert store.execute("SELECT rewind_count FROM sessions ORDER BY id") == [(1,), (1,)]
        assert store.execute("SELECT value FROM state_meta WHERE key='legacy_refusal_repair'") == [("1",)]


def test_uncaught_rung_error_preserves_prior_autocommit_declarations(tmp_path):
    execute(tmp_path, migration("0.23.5"))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at,created_source,handoff_state)
        VALUES('worker','cli',0,'subagent','pending');
        CREATE TRIGGER reject_config BEFORE UPDATE OF model_config ON sessions
        BEGIN SELECT RAISE(ABORT,'owner denies update'); END;
        DELETE FROM state_meta WHERE key='fts_storage_version';
    """)
    install = discover(tmp_path)
    result = run(install, [migration("0.23.6")], evidence=detect(install), reporter=Mock(spec=Reporter))
    # v0.23.6:_schema.py:1114-1129 precedes the rung at :1292-1303, which only catches OperationalError.
    assert len(result.owed) == 1 and "open stopped" in result.owed[0].message
    for name in ("idx_sessions_model_config_key_live", "sessions_list_revision_update"):
        assert store.execute(f"SELECT name FROM sqlite_schema WHERE name='{name}'") == [(name,)]
    assert store.execute("SELECT model_config FROM sessions WHERE id='worker'") == [(None,)]
    assert store.execute("SELECT version FROM schema_version") == [(33,)]
    assert store.execute("SELECT value FROM state_meta WHERE key='fts_storage_version'") == []


@pytest.mark.parametrize("target", ("0.23.1", "0.23.6", "1.0.2"))
def test_fresh_seed_error_stops_after_prior_statements(tmp_path, target):
    store = Store(tmp_path / "state.db")
    store.executescript("""
        CREATE TABLE schema_version(version INTEGER NOT NULL);
        CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TRIGGER reject_created_at BEFORE INSERT ON state_meta
        WHEN NEW.key='store_created_at_utc' BEGIN SELECT RAISE(ABORT,'seed failure'); END;
    """)
    install = discover(tmp_path)
    # Detection holds an unstamped store with a user's trigger; this is the opener's own answer to it.
    evidence = detect(install)
    assert evidence.unrecognised
    result = run(install, [migration(target)], evidence=replace(evidence, unrecognised=()),
                 reporter=Mock(spec=Reporter))
    # v1.0.2:_schema.py:1147-1163 seeds one statement at a time in the no-version branch.
    assert len(result.owed) == 1 and "open stopped" in result.owed[0].message
    stamp = {"0.23.1": 33, "0.23.6": 34, "1.0.2": 35}[target]
    assert store.execute("SELECT version FROM schema_version") == [(stamp,)]
    assert store.execute("SELECT key FROM state_meta") == [("store_instance_id",)]
    assert store.execute("SELECT 1 FROM sqlite_schema WHERE name='messages_fts'") == []


@pytest.mark.parametrize("target", ("0.21.4", "0.21.7", "0.22.2", "0.22.1", "0.22.3", "0.23.0", "0.23.2"))
@pytest.mark.parametrize("fail_cleanup", (False, True))
def test_legacy_empty_alignment_matches_tagged_commits_and_reopen(tmp_path, target, fail_cleanup):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    raw_sql = """DROP TABLE messages_fts;
        CREATE VIRTUAL TABLE messages_fts USING fts5(content, tool_name, tool_calls,
            content='messages', content_rowid='id');"""
    store.executescript("""
        DROP TRIGGER messages_fts_insert;
        DROP TRIGGER messages_fts_delete;
        DROP TRIGGER messages_fts_update;
        DROP VIEW messages_fts_src;
        DROP TRIGGER messages_fts_trigram_insert;
        DROP TRIGGER messages_fts_trigram_delete;
        DROP TRIGGER messages_fts_trigram_update;
        DROP TABLE messages_fts_trigram;
        DROP VIEW messages_fts_trigram_src;
        DELETE FROM state_meta WHERE key='fts_storage_version';
        INSERT INTO state_meta VALUES('fts_rebuild_high_water','4'),('fts_rebuild_progress','0'),
                                      ('fts_tool_full_content_high_water','0');
    """ + raw_sql)
    if fail_cleanup:
        store.execute("""CREATE TRIGGER reject_retired BEFORE DELETE ON state_meta
            WHEN OLD.key='fts_tool_full_content_high_water' BEGIN SELECT RAISE(ABORT,'keep retired'); END""")
    # v2026.9.21 schema:355-379, fts:327-333; v0.22.1 fts:328-334;
    # v0.23.2 schema:343-380, fts:306-322. Reproduce the implicit commit using inert SQL.
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as oracle:
        oracle.executescript("CREATE TABLE messages(id,content,tool_name,tool_calls);"
                             "CREATE TABLE state_meta(key,value);"
                             "INSERT INTO state_meta VALUES('h',4),('p',0),('retired',0);")
        oracle.execute("SAVEPOINT fts_align_empty")
        oracle.executescript("CREATE VIEW messages_fts_src AS SELECT * FROM messages;"
                             "CREATE VIRTUAL TABLE messages_fts USING fts5(content,tool_name,tool_calls,"
                             "content='messages_fts_src',content_rowid='id');")
        oracle.execute("DELETE FROM state_meta WHERE key IN ('h','p')")
        if not fail_cleanup:
            oracle.execute("DELETE FROM state_meta WHERE key='retired'")
        with pytest.raises(sqlite3.OperationalError, match="no such savepoint"):
            oracle.execute("RELEASE fts_align_empty")
        assert oracle.execute("SELECT key FROM state_meta").fetchall() == (
            [("retired",)] if fail_cleanup else []
        )
        assert "messages_fts_src" in oracle.execute(
            "SELECT sql FROM sqlite_schema WHERE name='messages_fts'"
        ).fetchone()[0]
    install = discover(tmp_path)
    result = run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    assert not result.owed
    (word_sql,), = store.execute("SELECT sql FROM sqlite_schema WHERE name='messages_fts'")
    assert "messages_fts_src" in word_sql
    assert store.execute("SELECT key FROM state_meta WHERE key LIKE 'fts_rebuild_%'") == []
    # The second tagged open no longer takes the alignment branch. It ensures T and stamps the layout.
    assert store.execute("SELECT 1 FROM sqlite_schema WHERE name='messages_fts_trigram'") == [(1,)]
    assert store.execute("SELECT value FROM state_meta WHERE key='fts_tool_full_content_high_water'") == (
        [("0",)] if fail_cleanup else []
    )
    assert execute(tmp_path, move) == [True]
    assert store.execute("SELECT value FROM state_meta WHERE key='fts_storage_version'") == [("3",)]
    assert_fts_integrity(store.path)


@pytest.mark.parametrize(
    "target", ("0.21.4", "0.21.5", "0.21.6", "0.21.7", "0.22.0", "0.22.2", "0.22.1", "0.22.3")
)
def test_layout_stamp_during_failed_stale_recovery(tmp_path, target):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(3,'s','user','needle',0);
        DELETE FROM state_meta WHERE key='fts_storage_version';
        INSERT INTO state_meta VALUES('fts_stale','1');
        CREATE TRIGGER keep_stale BEFORE DELETE ON state_meta WHEN OLD.key='fts_stale'
        BEGIN SELECT RAISE(ABORT,'keep stale'); END;
    """)
    install = discover(tmp_path)
    result = run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    assert [(o.kind, o.message.split(':')[0]) for o in result.owed] == [("damaged", "F04")]
    assert store.execute("SELECT value FROM state_meta WHERE key='fts_stale'") == [("1",)]
    # v2026.9.21 schema:1080-1095 stamps before :633-675 rolls back recovery.
    # v0.22.3 schema:1020-1048 stamps after init and explicitly vetoes a stale marker.
    expected = [] if target == "0.22.3" else [("3",)]
    assert store.execute("SELECT value FROM state_meta WHERE key='fts_storage_version'") == expected


def test_failed_empty_alignment_drop_keeps_word_writers(tmp_path):
    target = "0.22.3"
    execute(tmp_path, migration(target))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        DROP VIEW messages_fts_src;
        CREATE VIEW messages_fts_src AS SELECT id,content,tool_name,tool_calls FROM messages;
    """)
    word_objects = """
        SELECT name,sql FROM sqlite_schema WHERE name IN (
            'messages_fts','messages_fts_insert','messages_fts_delete','messages_fts_update','messages_fts_src'
        ) ORDER BY name
    """
    before = store.execute(word_objects)
    assert len(before) == 5

    def deny_word_drop(action, name, *_):
        if action == sqlite3.SQLITE_DROP_VTABLE and name == "messages_fts":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    @contextmanager
    def open_with_denied_drop(ctx, member, write, machine):
        with BINDING.open_work(ctx, member, write, machine) as (db, memory):
            if write:
                db.set_authorizer(deny_word_drop)
            try:
                yield db, memory
            finally:
                if write:
                    db.set_authorizer(None)

    binding = replace(BINDING, open_work=open_with_denied_drop)
    registry = Registry(plan.PLANS, plan.PASSES, {"state-open": binding}, VARIANTS, **CATALOGUE)
    move = replace(migration(target), steps=registry.steps(target))
    install = discover(tmp_path)
    result = run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    assert [o.message for o in result.owed] == ["F04: Word-source alignment failed; open stopped."]
    # v0.22.3 schema:368-375,392-401 rolls back the trigger drops if DROP TABLE fails before DDL.
    assert store.execute(word_objects) == before
    assert execute(tmp_path, migration(target)) == [False]


def test_late_fts_terminal_sweep_includes_high_water_minus_999(tmp_path):
    move = migration("0.22.6")
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES
            (1000,'s','user','boundary',0), (1001,'s','user','boundary',0), (2001,'s','user','boundary',0);
        INSERT INTO messages_fts(messages_fts) VALUES('delete-all');
        INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('delete-all');
        INSERT INTO state_meta VALUES('fts_rebuild_high_water','2000'),('fts_rebuild_progress','2000');
    """)
    # v0.23.0:hermes_state_search.py:356-367,399-409 uses id > H-1000, not >=.
    assert execute(tmp_path, move) == [False]
    for table in ("messages_fts", "messages_fts_trigram"):
        assert match(store, table, "boundary") == [(1001,), (2001,)]
    assert store.execute("SELECT key FROM state_meta WHERE key LIKE 'fts_rebuild_%'") == []


def test_legacy_nullable_active_heals_only_null_rows(tmp_path):
    move = migration("0.21.4")
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        DROP TABLE messages;
        CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,
                              timestamp REAL,tool_calls TEXT,active INT);
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        INSERT INTO messages VALUES (1,'s','user','legacy',0,NULL,NULL),
            (2,'s','user','inactive',1,NULL,0), (3,'s','user','active',2,NULL,1);
    """)
    # v2026.9.21 schema:958-967 heals NULL even when the main stamp is already current.
    assert execute(tmp_path, move) == [False]
    assert store.execute("SELECT id,active FROM messages ORDER BY id") == [(1, 1), (2, 0), (3, 1)]
    assert execute(tmp_path, move) == [True]


def match(store, table, token):
    return store.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH '{token}' ORDER BY rowid")


@pytest.mark.parametrize("target", ("0.21.4", "0.22.1", "0.22.3", "0.22.6", "0.23.2", "0.23.3", "1.0.2"))
def test_raw_alignment_discards_malformed_frontier(tmp_path, target):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES
            (1,'s','user','grayhound first',0), (2,'s','user','grayhound second',0),
            (6,'s','tool','head ' || printf('%.*c',8192,'x') || ' tailtoken',0);
        INSERT INTO messages_fts_trigram(messages_fts_trigram,rowid,content,tool_name)
            VALUES('delete',2,'grayhound second',NULL);
        DROP TRIGGER messages_fts_insert;
        DROP TRIGGER messages_fts_delete;
        DROP TRIGGER messages_fts_update;
        DROP TABLE messages_fts;
        CREATE VIRTUAL TABLE messages_fts USING fts5(content, tool_name, tool_calls,
            content='messages', content_rowid='id');
        INSERT INTO messages_fts(messages_fts) VALUES('rebuild');
        INSERT INTO state_meta VALUES('fts_rebuild_high_water','not-an-integer'),('fts_rebuild_progress','0');
    """)
    assert match(store, "messages_fts", "tailtoken") == [(6,)]
    assert match(store, "messages_fts_trigram", "grayhound") == [(1,)]
    # v2026.9.21 schema:351-379 replaces W only; v0.22.3 schema:376-389 also rebuilds T
    # on shared high-water row presence, before deleting both markers.
    assert execute(tmp_path, move) == [False]
    assert store.execute("SELECT key FROM state_meta WHERE key LIKE 'fts_rebuild_%'") == []
    assert match(store, "messages_fts", "tailtoken") == []
    assert match(store, "messages_fts", "head") == [(6,)]
    assert match(store, "messages_fts_trigram", "grayhound") == (
        [(1,)] if target in ("0.21.4", "0.22.1") else [(1,), (2,)]
    )
    assert execute(tmp_path, move) == [True]


@pytest.mark.parametrize("target", (
    "0.21.4", "0.22.1", "0.22.3", "0.22.6", "0.22.7", "0.23.0", "0.23.1", "0.23.2",
    "0.23.3", "0.23.4", "0.23.5", "0.23.6", "1.0.0", "1.0.1", "1.0.2",
))
def test_stale_full_recovery_discards_malformed_frontier(tmp_path, target):
    move = migration(target)
    execute(tmp_path, migration(move.source))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(3,'s','user','grayhound',0);
        INSERT INTO messages_fts(messages_fts) VALUES('delete-all');
        INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('delete-all');
        INSERT INTO state_meta VALUES('fts_stale','1'),('fts_rebuild_high_water','broken'),
                                     ('fts_rebuild_progress','broken');
    """)
    for table in ("messages_fts", "messages_fts_trigram"):
        assert match(store, table, "grayhound") == []
    # v2026.9.21 schema:633-661; v0.22.1:641-669; v0.22.3:657-688 recover both index families
    # and remove the shared frontier and stale key without inspecting the recorded cursor.
    assert execute(tmp_path, move) == [False]
    assert store.execute("SELECT key FROM state_meta WHERE key='fts_stale' OR key LIKE 'fts_rebuild_%'") == []
    for table in ("messages_fts", "messages_fts_trigram"):
        assert match(store, table, "grayhound") == [(3,)]
    assert_fts_integrity(store.path)
    before = {p.name: file_identity(p) for p in tmp_path.glob("state.db*")}
    assert execute(tmp_path, move) == [True]
    assert {p.name: file_identity(p) for p in tmp_path.glob("state.db*")} == before


@pytest.mark.parametrize("target", ("0.21.4", "0.22.6"))
def test_surviving_malformed_frontier_is_retained_by_worker(tmp_path, target):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(3,'s','user','needle',0);
        INSERT INTO state_meta VALUES('fts_rebuild_high_water','broken'),('fts_rebuild_progress','0');
    """)
    install = discover(tmp_path)
    result = run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    assert [(o.kind, o.message.split(':')[0]) for o in result.owed] == [("damaged", "F06")]
    assert store.execute("SELECT value FROM state_meta WHERE key LIKE 'fts_rebuild_%' ORDER BY key") == [
        ("broken",), ("0",),
    ]
    assert match(store, "messages_fts", "needle") == [(3,)]


@pytest.mark.parametrize("target", ("0.23.3", "0.23.4", "0.23.5", "1.0.2"))
def test_superseding_alignment_does_not_read_malformed_frontier(tmp_path, target):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        INSERT INTO state_meta VALUES('fts_rebuild_high_water','bad'),('fts_rebuild_progress','bad'),
                                      ('fts_tool_full_content_high_water','0');
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(3,'s','user','needle',0);
    """)
    # v0.23.3:_schema.py:417-428,449-473 rebuilds W/T from source using only key presence.
    assert execute(tmp_path, move) == [False]
    assert store.execute("SELECT key FROM state_meta WHERE key LIKE 'fts_rebuild_%'") == []
    assert store.execute("SELECT key FROM state_meta WHERE key='fts_tool_full_content_high_water'") == []
    assert_fts_integrity(store.path)
    assert execute(tmp_path, move) == [True]


def test_ladder_keeps_pre_rung_stamp_when_foreign_trigger_changes_it(tmp_path):
    execute(tmp_path, migration("0.23.5"))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        UPDATE schema_version SET version=32;
        INSERT INTO sessions(id,source,started_at,created_source,handoff_state)
            VALUES('p','cli',0,'subagent','pending');
        INSERT INTO sessions(id,source,started_at,parent_session_id) VALUES('s','subagent',1,'p');
        CREATE TRIGGER advance_after_retag AFTER UPDATE OF model_config ON sessions WHEN NEW.id='s'
            BEGIN UPDATE schema_version SET version=34; END;
    """)
    # v0.23.6:_schema.py:1143-1160 hands the same current_version to rungs 33 and 34.
    assert execute(tmp_path, migration("0.23.6")) == [False]
    assert store.execute("SELECT id,model_config FROM sessions ORDER BY id") == [
        ("p", '{"_chat_adopted":true}'), ("s", '{"_delegate_from":"p"}'),
    ]


@pytest.mark.parametrize("target", ("0.20.2", "0.20.3", "0.20.4", "0.20.5", "0.20.6", "0.21.0"))
def test_floor_publishes_entry_stamp_after_layout_trigger(tmp_path, target):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        UPDATE schema_version SET version=25;
        DELETE FROM state_meta WHERE key='fts_storage_version';
        CREATE TRIGGER advance_after_layout AFTER INSERT ON state_meta WHEN NEW.key='fts_storage_version'
        BEGIN UPDATE schema_version SET version=27; END;
    """)
    # v2026.8.16 schema:883-891,1135-1163 and v2026.8.31:1051-1070,1314-1342.
    assert execute(tmp_path, move) == [False]
    assert store.execute("SELECT version FROM schema_version") == [(26,)]
    assert execute(tmp_path, move) == [True]


@pytest.mark.parametrize(
    "target", ("0.21.6", "0.21.7", "0.22.0", "0.22.2", "0.22.1", "0.22.3", "0.22.4", "0.22.5")
)
def test_ladder_publishes_entry_stamp_after_uid_trigger(tmp_path, target):
    execute(tmp_path, migration("0.21.5"))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(3,'s','user','needle',0);
        CREATE TRIGGER advance_after_uid AFTER UPDATE OF message_uid ON messages
        BEGIN UPDATE schema_version SET version=33; END;
    """)
    # v0.21.6/v0.22.1 schema:988-1000,1055-1062,1107-1111; v0.22.3:1006-1018,1105-1111,1133-1137.
    move = migration(target)
    assert execute(tmp_path, move) == [False]
    assert store.execute("SELECT length(message_uid) FROM messages") == [(32,)]
    stamp = 32 if target in ("0.22.3", "0.22.4", "0.22.5") else 31
    assert store.execute("SELECT version FROM schema_version") == [(stamp,)]
    assert execute(tmp_path, move) == [True]


@pytest.mark.parametrize(("target", "stamp"), (("0.21.6", 31), ("0.22.1", 31), ("0.22.3", 32), ("1.0.2", 35)))
@pytest.mark.parametrize("case", ("far", "gap", "edge"))
def test_uid_leaves_unreachable_window_without_withholding_stamp(tmp_path, target, stamp, case):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    edge = 9223372036854774000
    rows, cursor, last = {
        "far": ((3, 9223372036854775000), None, 2000),
        "gap": ((2000, 4000, 4001, 20004000, edge, edge + 1), None, edge),
        "edge": ((edge, edge + 1), edge - 2000, edge),
    }[case]
    with closing(sqlite3.connect(store.path, autocommit=True)) as db:
        db.execute("UPDATE schema_version SET version=?", (stamp - 1,))
        db.execute("DELETE FROM state_meta WHERE key='message_uid_backfill'")
        if cursor is not None:
            db.execute("INSERT INTO state_meta VALUES('message_uid_backfill_id', ?)", (str(cursor),))
        db.execute("INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0)")
        db.executemany(
            "INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(?,'s','user','row',0)",
            [(row,) for row in rows],
        )
        db.execute("UPDATE messages SET message_uid=NULL")
    # Tagged ID/rowid windows end at low+2000, inclusive. The next upper after `last` cannot bind.
    assert execute(tmp_path, move) == [False]
    assert store.execute("SELECT id,message_uid IS NOT NULL FROM messages ORDER BY id") == [
        (row, int(row <= last)) for row in rows
    ]
    assert store.execute("SELECT version FROM schema_version") == [(stamp,)]
    assert store.execute("SELECT key,value FROM state_meta WHERE key LIKE 'message_uid_backfill%'") == [
        ("message_uid_backfill_id", str(last)),
    ]
    before = file_identity(store.path)
    assert execute(tmp_path, move) == [True]
    assert file_identity(store.path) == before


@pytest.mark.parametrize("target", ("0.21.6", "0.22.1"))
def test_uid_window_includes_its_upper_id(tmp_path, target):
    move = migration(target)
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        DELETE FROM state_meta WHERE key='message_uid_backfill';
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        INSERT INTO messages(id,session_id,role,content,timestamp) VALUES
            (2000,'s','user','row',0),(4000,'s','user','row',0),(4001,'s','user','row',0);
        UPDATE messages SET message_uid=NULL;
    """)
    # v0.21.6 and v0.22.1:hermes_state_schema.py:1128-1137 use id <= upper.
    assert execute(tmp_path, move) == [False]
    assert store.execute("SELECT id,length(message_uid) FROM messages ORDER BY id") == [
        (2000, 32), (4000, 32), (4001, 32),
    ]
    assert store.execute("SELECT value FROM state_meta WHERE key='message_uid_backfill'") == [("1",)]


@pytest.mark.parametrize("event", ("insert", "delete", "update"))
def test_projection_repair_compares_complete_trigger_sql(tmp_path, event):
    move = migration("1.0.2")
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    name = f"sessions_list_revision_{event}"
    when = "WHEN old.project_id IS NOT new.project_id" if event == "update" else ""
    store.executescript(f"DROP TRIGGER {name}; CREATE TRIGGER {name} AFTER {event} ON sessions "
                        f"{when} BEGIN SELECT 1; END;")
    # v1.0.2:_schema.py:360-392 compares all three trigger bodies, not fragments.
    assert execute(tmp_path, move) == [False]
    statements = (
        "INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0)",
        "UPDATE sessions SET project_id='p' WHERE id='s'",
        "DELETE FROM sessions WHERE id='s'",
    )
    for i, statement in enumerate(statements, 1):
        store.execute(statement)
        assert store.execute("SELECT value FROM state_meta WHERE key='sessions_list_revision'") == [(str(i),)]


def test_cjk_catalog_lookup_does_not_detach_trigger_for_different_case_parent(tmp_path):
    move = migration("0.23.0")
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        CREATE TABLE MESSAGES_FTS_CJK(important TEXT);
        INSERT INTO MESSAGES_FTS_CJK VALUES('preserve');
        CREATE TRIGGER messages_fts_cjk_insert AFTER INSERT ON messages
            BEGIN INSERT INTO MESSAGES_FTS_CJK VALUES(new.content); END;
    """)
    # v0.23.0:hermes_state_fts.py:359-388 looks up the parent with exact catalog spelling.
    assert execute(tmp_path, move) == [True]
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        INSERT INTO messages(session_id,role,content,timestamp) VALUES('s','user','sink',0);
    """)
    assert store.execute("SELECT important FROM MESSAGES_FTS_CJK ORDER BY rowid") == [
        ("preserve",), ("sink",),
    ]
    assert store.execute("SELECT key FROM state_meta WHERE key='fts_cjk_stale'") == []


_UNREADABLE_ZEROED = (
    "0.20.1", "0.20.6", "0.21.0", "0.21.1", "0.21.2", "0.21.3", "0.21.4", "0.23.2", "0.23.3", "1.0.2",
)


@pytest.mark.parametrize("target", _UNREADABLE_ZEROED)
def test_q01_unreadable_zeroed_header_of_another_user_is_not_probed(tmp_path, target, monkeypatch):
    # The release's owner-read repair fails on another user's file: Q01 before any header probe.
    if not Machine.current().platform.posix_modes:
        pytest.skip("requires stored POSIX permissions")
    path = tmp_path / "state.db"
    path.write_bytes(bytes(100))
    before = path.stat()
    move = migration(target)
    install = discover(tmp_path)
    evidence = detect(install)
    read_prefix = View.read_prefix
    info = View.info

    def no_header_read(view, key, size):
        if key == "state.db":
            pytest.fail("Q01 must refuse an unreadable stored mode before probing the header")
        return read_prefix(view, key, size)

    def foreign(view, rel="", **kwargs):
        entry = info(view, rel, **kwargs)
        if rel == "state.db" and entry is not None:
            entry = replace(entry, uid=os.geteuid() + 1, owned_by_effective_user=False)
        return entry

    monkeypatch.setattr(View, "read_prefix", no_header_read)
    monkeypatch.setattr(View, "info", foreign)
    path.chmod(0)
    try:
        with pytest.raises(MigrationRolledBackError, match=r"Q01: Cannot establish a readable state\.db"):
            run(install, [move], evidence=evidence, reporter=Mock(spec=Reporter))
        assert path.stat().st_mode & 0o777 == 0
        assert path.stat().st_ino == before.st_ino
        assert path.stat().st_mtime_ns == before.st_mtime_ns
        assert not list(tmp_path.glob("state.db.*.bak"))
    finally:
        path.chmod(0o600)
    assert path.read_bytes() == bytes(100)


@pytest.mark.parametrize("target", _UNREADABLE_ZEROED)
def test_owned_unreadable_zeroed_store_is_repaired_then_set_aside(tmp_path, target):
    # S7R-02: the release first restores owner read and write on its own store, then its pre-open
    # gate sets the zeroed store aside and opens a fresh one; the pair does the same.
    if not Machine.current().platform.posix_modes:
        pytest.skip("requires stored POSIX permissions")
    path = tmp_path / "state.db"
    path.write_bytes(bytes(100))
    path.chmod(0)
    install = discover(tmp_path)
    result = run(install, [migration(target)], evidence=detect(install), reporter=Mock(spec=Reporter))
    (backup,) = tmp_path.glob("state.db.zeroed-*.bak")
    assert [o.message for o in result.owed if o.kind == "damaged"] == [
        f"Q01: Replaced damaged state.db with a fresh session database; saved as {backup.name}."
    ]
    assert backup.stat().st_mode & 0o777 == 0o600 and backup.read_bytes() == bytes(100)
    assert path.read_bytes().startswith(b"SQLite format 3")


# Newer quarantines report scoped damage, so use run (not the no-debt execute helper).
@pytest.mark.parametrize(("target", "stamp", "expected"), (
    ("0.20.1", 25, ("zeroed", "fresh", "refuse")),
    ("0.20.6", 26, ("zeroed", "fresh", "refuse")),
    ("0.21.0", 26, ("zeroed", "zeroed", "refuse")),
    ("0.21.1", 30, ("zeroed", "zeroed", "refuse")),
    ("0.21.2", 30, ("zeroed", "zeroed", "notadb")),
    ("0.21.3", 30, ("zeroed", "zeroed", "notadb")),
    ("0.21.4", 30, ("zeroed", "zeroed", "notadb")),
    ("0.23.2", 33, ("zeroed", "zeroed", "notadb")),
    ("0.23.3", 33, ("zeroed", "zeroed", "notadb")),
    ("1.0.2", 35, ("zeroed", "zeroed", "notadb")),
))
@pytest.mark.parametrize(("sample", "raw"), ((0, b"\x00\x00"), (1, b""), (2, b"not SQLite")))
def test_tagged_preopen_header_gate_matrix(tmp_path, target, stamp, expected, sample, raw):
    path = tmp_path / "state.db"
    path.write_bytes(raw)
    before = file_identity(path)
    move = migration(target)
    install = discover(tmp_path)

    def apply():
        return run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))

    kind = expected[sample]
    if kind == "refuse":
        with pytest.raises(MigrationRolledBackError, match=r"Q01: Cannot open headerless state\.db"):
            apply()
        assert file_identity(path) == before
        assert not list(tmp_path.glob("state.db.*.bak"))
        return
    result = apply()
    backups = list(tmp_path.glob("state.db.*.bak"))
    if kind == "fresh":
        assert not backups and not result.owed
    else:
        backup, = backups
        assert backup.name.startswith(f"state.db.{kind}-") and backup.read_bytes() == raw
        entry, = result.owed
        assert (entry.home, entry.kind) == ("root", "damaged")
        assert entry.message.startswith("Q01: Replaced damaged state.db") and backup.name in entry.message
    store = Store(path)
    assert store.execute("SELECT version FROM schema_version") == [(stamp,)]
    assert store.execute("SELECT count(*) FROM sessions") == [(0,)]
    assert execute(tmp_path, move) == [True]


@pytest.mark.parametrize("raw", (b"", b"not sqlite"))
def test_quarantine_moves_link_entry_not_its_target(tmp_path, raw):
    target = tmp_path / "actual.db"
    target.write_bytes(raw)
    before = file_identity(target)
    link = tmp_path / "state.db"
    try:
        link.symlink_to(target.name)
    except (OSError, NotImplementedError):
        pytest.skip("requires symlink support")
    # v1.0.2:_holder.py:524-544 quarantines before the ordinary permissions check;
    # _state/dbfile.py:684-704 renames the main entry plus only WAL and SHM.
    install = discover(tmp_path)
    move = migration("1.0.2")
    report = run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    (backup,) = tmp_path.glob("state.db.*.bak")
    (entry,) = report.owed
    assert entry.kind == "damaged" and entry.message.startswith("Q01:") and backup.name in entry.message
    assert backup.is_symlink() and backup.readlink() == Path(target.name)
    assert not link.is_symlink()
    assert Store(link).execute("SELECT version FROM schema_version") == [(35,)]
    assert file_identity(target) == before


def test_renumbered_preexisting_usage_orphan_is_kept(tmp_path):
    move = migration("0.23.0")
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        DROP TABLE session_model_usage;
        CREATE TABLE session_model_usage(session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            model TEXT NOT NULL,billing_provider TEXT,billing_base_url TEXT,billing_mode TEXT,task TEXT,
            api_call_count INTEGER,input_tokens INTEGER,output_tokens INTEGER,cache_read_tokens INTEGER,
            cache_write_tokens INTEGER,reasoning_tokens INTEGER,estimated_cost_usd REAL,actual_cost_usd REAL,
            cost_status TEXT,cost_source TEXT,first_seen REAL,last_seen REAL,
            PRIMARY KEY(session_id,model,billing_provider,billing_base_url,billing_mode));
        INSERT INTO session_model_usage(rowid,session_id,model,billing_provider,billing_base_url,billing_mode,
            task,api_call_count,input_tokens,output_tokens,cache_read_tokens,cache_write_tokens,
            reasoning_tokens,estimated_cost_usd,actual_cost_usd) VALUES
            (80,'orphan','model',NULL,NULL,NULL,NULL,3,7,0,0,0,0,0,0),
            (90,'orphan','model','','','', '',4,8,0,0,0,0,0,0);
    """)
    # Tagged v0.23.0:hermes_state_schema.py:896-936 keeps the first orphan under FK OFF
    # but does not copy rowid. The engine matches the kept row by its values, not its rowid.
    execute(tmp_path, move)
    kept = store.execute("SELECT session_id,model,api_call_count,input_tokens FROM session_model_usage")
    assert [tuple(row) for row in kept] == [("orphan", "model", 3, 7)]


def test_known_difference_effective_journal_expansion_is_not_read(tmp_path):
    move = migration("0.23.0")
    execute(tmp_path, move)
    store = Store(tmp_path / "state.db")
    store.execute("PRAGMA journal_mode=DELETE")
    (tmp_path / "config.yaml").write_text('database: {journal_mode: "${FIXTURE_JOURNAL_MODE}"}\n',
                                         encoding="utf-8")
    (tmp_path / ".env").write_text("FIXTURE_JOURNAL_MODE=delete\n", encoding="utf-8")
    # The tagged effective reader expands persisted variables before resolving the mode.
    # This round still reads the raw YAML, so the unrecognized string takes default WAL.
    assert execute(tmp_path, move) == [False]
    assert store.execute("PRAGMA journal_mode") == [("wal",)]


def test_known_difference_s11_hold_masks_bad_uid_cursor(tmp_path):
    execute(tmp_path, migration("0.23.5"))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        UPDATE schema_version SET version=32;
        DELETE FROM state_meta WHERE key IN ('message_uid_backfill','legacy_refusal_repair');
        INSERT INTO state_meta VALUES('message_uid_backfill_id','bad');
        INSERT INTO sessions(id,source,started_at) VALUES('p','cli',0);
        INSERT INTO sessions(id,source,started_at,parent_session_id,model_config)
            VALUES('bad','subagent',0,'p','{bad');
        INSERT INTO sessions(id,source,started_at,parent_session_id,created_source,handoff_state)
            VALUES('good','cli',1,'p','subagent','pending');
    """)
    install = discover(tmp_path)
    result = run(install, [migration("0.23.6")], evidence=detect(install), reporter=Mock(spec=Reporter))
    assert [o.message.split(':')[0] for o in result.owed] == ["S11"]
    assert store.execute("SELECT value FROM state_meta WHERE key='message_uid_backfill_id'") == [("bad",)]
    assert store.execute("SELECT model_config FROM sessions WHERE id='good'") == [('{"_chat_adopted":true}',)]


def test_known_difference_rung35_walk_accepts_malformed_intermediate_marker(tmp_path):
    execute(tmp_path, migration("1.0.0"))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        UPDATE schema_version SET version=34;
        INSERT INTO sessions(id,source,started_at,end_reason) VALUES('parent','cli',0,'compression');
        INSERT INTO sessions(id,source,started_at,parent_session_id,model_config) VALUES
            ('segment','cli',1,'parent','{bad'),('leaf','cli',2,'parent','{"_delegate_from":"segment"}');
    """)
    assert execute(tmp_path, migration("1.0.1")) == [False]
    assert store.execute("SELECT model_config FROM sessions WHERE id='leaf'") == [
        ('{"_delegate_from":"parent"}',),
    ]
    assert store.execute("SELECT version FROM schema_version") == [(35,)]


def test_rung35_resolves_all_proofs_before_changing_edges(tmp_path):
    execute(tmp_path, migration("1.0.0"))
    store = Store(tmp_path / "state.db")
    store.executescript("""
        UPDATE schema_version SET version=34;
        INSERT INTO sessions(id,source,started_at,parent_session_id,end_reason,model_config) VALUES
            ('a','cli',0,NULL,'compression','{"_subagent_id":"a"}'),
            ('b','cli',0,'a','compression','{"_subagent_id":"b","_delegate_from":"else"}'),
            ('c','cli',0,'a',NULL,'{"_delegate_from":"b"}');
    """)
    # v1.0.0:_schema_ddl.py:80-113 proves C through B before rebinding B to A.
    assert execute(tmp_path, migration("1.0.1")) == [False]
    assert store.execute("SELECT json_extract(model_config,'$._delegate_from') FROM sessions "
                         "WHERE id IN ('b','c') ORDER BY id") == [("a",), ("a",)]
    assert store.execute("SELECT version FROM schema_version") == [(35,)]
