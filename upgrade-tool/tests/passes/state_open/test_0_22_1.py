"""The later version-31 declaration on the 0.22.1 branch."""

import os
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from sqlite3 import connect
from unittest.mock import Mock

import harness
import pytest
from harness import CATALOGUE
from test_0_22_6 import _files, _previous, migration
from test_state_open import ENGINE, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import PassState, Registry, StopMember
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.state_open import BINDING, VARIANTS
from hermes_upgrade.passes.state_open_memory import Memory, State
from hermes_upgrade.routines.fts_align_word_source import since_0_21_4 as align
from hermes_upgrade.routines.fts_stamp_layout import since_0_21_4 as stamp
from hermes_upgrade.routines.messages_uid_backfill import since_0_21_6 as uid
from hermes_upgrade.routines.state_fresh_version import since_0_21_6 as fresh
from hermes_upgrade.routines.state_version_advance import since_0_21_6 as advance

TARGET = "0.22.1"


def test_ledger_tables_enter_without_schema_32(tmp_path: Path):
    root = harness.stage("fresh-0.22.2", "0.22.2", tmp_path)
    assert execute(root, migration("0.22.2", TARGET)) == [False]
    actual = harness.snapshot(root)["state.db"]
    assert actual["tables"]["schema_version"]["rows"] == [{"version": 31}]
    assert {"session_admissions", "worker_executions"} <= actual["tables"].keys()
    sessions = next(row for row in actual["sqlite_master"] if row["name"] == "sessions")
    assert "transcript_revision" not in sessions["sql"]
    assert execute(root, migration("0.22.2", TARGET)) == [True]


def _owned(home: Path, prefix: str = "") -> list:
    names = ("runtime_epoch", "session_admissions", "worker_executions", "worker_receipts")
    with closing(connect(home / prefix / "state.db")) as db:
        objects = [
            r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE tbl_name IN (?,?,?,?)", names)
        ]
    return [
        harness.Owned(prefix + "cache/schema_columns.json"),
        harness.Owned(
            prefix + "state.db",
            objects=[*objects, "sessions_runtime_ledger_delete_guard", "sessions", "async_delegations"],
            tables=list(names),
            columns={
                "sessions": ["runtime_revision", "runtime_generation"],
                "async_delegations": ["owner_execution_id"],
            },
            pragmas=["*"],
            metadata=True,
        ),
    ]


@pytest.mark.parametrize("lineage,before,after", harness.pairs(TARGET))
def test_golden(tmp_path, lineage, before, after):
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    assert not all(execute(root, move))
    owned = _owned(root)
    if (root / "profiles/fixture/state.db").exists():
        owned += _owned(root, "profiles/fixture/")
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *ENGINE])
    files = _files(root)
    assert all(execute(root, move))
    assert _files(root) == files


@pytest.mark.parametrize("release", RELEASES[RELEASES.index(TARGET) :])
@pytest.mark.parametrize("lineage", ["0.20.0", "fresh-0.21.1"])
def test_later(tmp_path, lineage, release):
    root = harness.stage(lineage, release, tmp_path)
    files = _files(root)
    assert all(execute(root, migration(_previous(TARGET), TARGET)))
    assert _files(root) == files


@pytest.mark.parametrize("external", [False, True])
def test_wal_managed_leaf_and_external_backend(tmp_path, external):
    (tmp_path / "config.yaml").write_text("database: {journal_mode: wal}\n")
    if external:
        (tmp_path / ".env").write_text("HERMES_CONFIG_BACKEND='remote'\n")
    host = replace(
        Machine.current(),
        sqlite_version=(3, 54, 1),
        mount_type=lambda _: "ext4",
        managed_file=lambda key: b"database: {journal_mode: delete}\n" if key == "config.yaml" else None,
    )
    only = Registry(
        plan.PLANS, plan.PASSES, {"state-open": replace(BINDING, machine=host)}, VARIANTS, **CATALOGUE,
    )
    move = replace(migration(_previous(TARGET), TARGET), steps=only.steps(TARGET))
    install = discover(tmp_path)
    report = run(install, [move], reporter=Mock(spec=Reporter), evidence=detect(install))
    with closing(connect(tmp_path / "state.db")) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
    # The offline non-file backend guard keeps rollback mode, but optional WAL deferral is silent.
    assert not report.owed
    assert (tmp_path / "config.yaml").read_bytes() == b"database: {journal_mode: wal}\n"


def test_created(tmp_path, target: str = TARGET):
    before = _previous(target)
    root = harness.stage(f"fresh-{before}", before, tmp_path)
    (root / "state.db").unlink()
    cache = "cache/schema_columns.json"
    (root / cache).unlink()
    move = migration(before, target)
    start = datetime.now(UTC)
    assert execute(root, move) == [False]
    end = datetime.now(UTC)
    expected = harness.expected(f"fresh-{target}", target)["state.db"]
    actual = harness.snapshot(root)["state.db"]
    # The driver also opens delivery and room surfaces; their catalog is not state-open's.
    objects = {
        row["name"]
        for row in expected["sqlite_master"]
        if row["name"] in {a["name"] for a in actual["sqlite_master"]}
    }
    assert {row["name"] for row in actual["sqlite_master"]} == objects
    tables = set(actual["tables"])
    assert {"schema_version", "state_meta", "messages", "sessions"} <= tables
    if target == TARGET:
        assert "worker_receipts" in tables
    for family in ("messages_fts", "messages_fts_trigram"):
        shadow = family + "_data"
        if actual["tables"][shadow] != expected["tables"][shadow]:
            with closing(connect(root / "state.db")) as db:
                db.execute(f"INSERT INTO {family}({family}) VALUES ('integrity-check')")
                assert db.execute(f"SELECT count(*) FROM {family}_docsize").fetchone() == (0,)
            tables.remove(shadow)
    harness.assert_owned_matches(
        root,
        f"fresh-{target}",
        target,
        created=True,
        run=(start, end),
        owned=[
            harness.Owned(cache),
            harness.Owned(
                "state.db", objects=objects, tables=tables, pragmas=["*"], metadata=True,
                rows={"state_meta": lambda row: not row["key"].startswith("kanban_worker_source_retagged:")},
            ),
        ],
    )
    harness.assert_rest_untouched(
        root,
        f"fresh-{before}",
        before,
        owned=[harness.Owned("state.db"), harness.Owned(cache), *ENGINE],
    )
    assert execute(root, move) == [True]


def test_recovery(tmp_path):
    before = _previous(TARGET)
    lineage = f"fresh-{before}"
    root = harness.stage(lineage, before, tmp_path)
    crash_then_recover(root, before, TARGET)
    harness.assert_owned_matches(root, lineage, TARGET, owned=_owned(root))
    assert execute(root, migration(before, TARGET)) == [True]


def crash_then_recover(root: Path, before: str, target: str) -> None:
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_0_22_1 import *; execute(Path(sys.argv[1]), migration(*sys.argv[2:]))",
            str(root),
            before,
            target,
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"


@pytest.fixture
def writer(tmp_path):
    with closing(connect(tmp_path / "branch.db", autocommit=True)) as db:
        db.executescript(
            "CREATE TABLE state_meta(key TEXT PRIMARY KEY,value TEXT);"
            "CREATE TABLE schema_version(version INTEGER);"
        )
        yield db


def _branch_state(original: int | None = 30) -> State:
    return PassState(TARGET, Mock(), "state.db", Memory(original), Mock())


def test_fresh_then_reopen_is_the_first_layout_writer(writer):
    fresh.run(writer, _branch_state(None))
    assert writer.execute("SELECT version FROM schema_version").fetchall() == [(31,)]
    assert dict(writer.execute("SELECT * FROM state_meta"))["message_uid_backfill"] == "1"
    stamp.run(writer, _branch_state(None))
    assert writer.execute("SELECT value FROM state_meta WHERE key='fts_storage_version'").fetchone() is None
    stamp.run(writer, _branch_state(31))
    assert writer.execute("SELECT value FROM state_meta WHERE key='fts_storage_version'").fetchone() == ("3",)


@pytest.mark.parametrize("fts5", [False, True])
def test_existing_version_publication_does_not_depend_on_storage_stamp(writer, fts5):
    writer.execute("INSERT INTO schema_version VALUES (30)")
    state = _branch_state()
    state.extra.fts5 = fts5
    advance.run(writer, state)
    assert writer.execute("SELECT version FROM schema_version").fetchall() == [(31 if fts5 else 30,)]
    assert writer.execute("SELECT * FROM state_meta").fetchall() == []


@pytest.mark.parametrize("damage", ["id", "cursor", None])
def test_uid_cursor_walks_id_not_rowid(writer, damage):
    id_type = "TEXT" if damage == "id" else "INTEGER"
    writer.execute(f"CREATE TABLE messages(id {id_type},message_uid TEXT)")
    writer.execute("INSERT INTO messages VALUES (3,NULL),(8,NULL),(10,'retained')")
    writer.execute(
        "INSERT INTO state_meta VALUES ('message_uid_backfill_id', ?)",
        ("not a cursor" if damage == "cursor" else "3",),
    )
    if damage:
        with pytest.raises(StopMember):
            uid.run(writer, _branch_state())
        assert writer.execute("SELECT message_uid FROM messages ORDER BY rowid").fetchall() == [
            (None,),
            (None,),
            ("retained",),
        ]
        assert writer.execute("SELECT count(*) FROM state_meta").fetchone() == (1,)
    else:
        uid.run(writer, _branch_state())
        assert writer.execute("SELECT length(message_uid) FROM messages ORDER BY rowid").fetchall() == [
            (None,),
            (32,),
            (8,),
        ]
        assert writer.execute("SELECT * FROM state_meta").fetchall() == [("message_uid_backfill", "1")]


@pytest.mark.parametrize("populated", [False, True])
def test_old_word_alignment_keeps_trigram_layout_and_stamps(writer, populated):
    writer.executescript("""
        CREATE TABLE messages(id INTEGER PRIMARY KEY,content,tool_name,tool_calls,role);
        CREATE VIRTUAL TABLE messages_fts USING fts5(
            content,tool_name,tool_calls,content='messages',content_rowid='id');
        CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(
            content,tool_name,tool_calls,content='messages_fts_trigram_src',content_rowid='id',tokenize='trigram');
        INSERT INTO state_meta VALUES ('fts_tool_full_content_high_water','4'),
                                     ('fts_rebuild_high_water','4'),('fts_rebuild_progress','2');
    """)
    if populated:
        writer.execute(
            "INSERT INTO messages VALUES (4,replace(hex(zeroblob(4100)),'0','a')||' tail',NULL,NULL,'tool')"
        )
    old_tri = writer.execute("SELECT sql FROM sqlite_schema WHERE name='messages_fts_trigram'").fetchone()
    align.run(writer, _branch_state())
    assert (
        writer.execute("SELECT sql FROM sqlite_schema WHERE name='messages_fts_trigram'").fetchone()
        == old_tri
    )
    assert writer.execute("SELECT * FROM state_meta").fetchall() == [("fts_storage_version", "3")]
    assert writer.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'tail'").fetchall() == []
    assert writer.execute("SELECT count(*) FROM messages_fts_docsize").fetchone() == (int(populated),)
    if populated:
        assert writer.execute("SELECT substr(content,-4) FROM messages").fetchone() == ("tail",)
