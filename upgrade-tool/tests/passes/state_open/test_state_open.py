"""Exercise the complete target sequence through the real overlay, including recovery."""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.state_open import BINDING, HOLDS, VARIANTS

TARGET = "0.23.1"
SOURCE = "0.23.0"
CACHE = "cache/schema_columns.json"
SLOTS = plan.PLANS[TARGET]["state-open"]
ONLY = Registry(plan.PLANS, plan.PASSES, {"state-open": BINDING}, VARIANTS)
MIGRATION = api.Migration(SOURCE, TARGET, ONLY.steps(TARGET), holds=HOLDS[TARGET])


def execute(root: Path, migration: api.Migration = MIGRATION) -> list[bool]:
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    assert not result.owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def _pragmas(path: Path) -> dict:
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return {
            key: db.execute(f"PRAGMA {key}").fetchone()[0]
            for key in (
                "application_id",
                "user_version",
                "journal_mode",
                "page_size",
                "auto_vacuum",
                "encoding",
            )
        }


# DRIVER.md:1630 opens SessionDB; 1651-1657 are delivery/room passes. The rich
# fixture's refusal scan edits just these message cells (v0.23.1:hermes_state_legacy_refusal.py:201-215).
OWNED = [
    harness.Owned(CACHE),
    harness.Owned(
        "state.db",
        objects=["messages_display_revision_update"],
        tables=["schema_version", "sessions", "state_meta"],
        columns={"messages": ["active", "compacted", "display_kind", "display_metadata"]},
        pragmas=["*"],
        metadata=True,
    ),
]
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


def _compare(root: Path, lineage: str, before: str = SOURCE, after: str = TARGET) -> None:
    source = harness.expected(lineage, before)
    target = harness.expected(lineage, after)
    actual = harness.snapshot(root)
    transients = set()
    for path in ("state.db", "profiles/fixture/state.db"):
        if path not in target:
            continue
        old = {r["id"]: r for r in source[path]["tables"]["messages"]["rows"]}
        live = {r["id"]: r for r in actual[path]["tables"]["messages"]["rows"]}
        for row in target[path]["tables"]["messages"]["rows"]:
            key = row["id"]
            refused = (
                old[key]["display_kind"] != "content_refused" and row["display_kind"] == "content_refused"
            )
            if refused:
                # The open trigger clears identity. The later display-read (DRIVER.md:1670)
                # restores it; neither settled golden stage shows the intermediate NULL.
                assert live[key]["display_identity"] is None
                transients.add(key)
            else:
                assert live[key]["display_identity"] == old[key]["display_identity"]
    transient = harness.Owned(
        "state.db",
        columns={"messages": ["display_identity"]},
        rows={"messages": lambda row: row["id"] in transients},
    )
    harness.assert_owned_matches(root, lineage, after, owned=OWNED)
    harness.assert_rest_untouched(root, lineage, before, owned=[*OWNED, transient, *ENGINE])


@pytest.mark.parametrize("lineage,before,after", harness.pass_pairs("state-open", TARGET))
def test_golden(lineage: str, before: str, after: str, tmp_path: Path) -> None:
    root = harness.stage(lineage, before, tmp_path / "input")
    assert execute(root) == [False] * len(discover(root).homes)
    _compare(root, lineage, before, after)
    assert execute(root) == [True] * len(discover(root).homes)


@pytest.mark.parametrize("before,after,migration", [(SOURCE, TARGET, MIGRATION)])
def test_create(tmp_path: Path, before: str, after: str, migration: api.Migration) -> None:
    assert_created(tmp_path, before, after, migration)


def assert_created(tmp_path: Path, before: str, after: str, migration: api.Migration) -> None:
    lineage = "fresh-" + after
    root = harness.stage("fresh-" + before, before, tmp_path / "input")
    (root / "state.db").unlink()
    (root / CACHE).unlink()
    start = datetime.now(UTC)
    assert execute(root, migration) == [False]
    end = datetime.now(UTC)
    expected = harness.expected(lineage, after)["state.db"]
    actual = harness.snapshot(root)["state.db"]
    # The seed also calls delivery-ledger (DRIVER.md:1651). Everything else is created by this pass.
    objects = [r["name"] for r in expected["sqlite_master"] if r["tbl_name"] != "delivery_obligations"]
    owned = set(expected["tables"]) - {"delivery_obligations"}
    # Empty FTS5 structure records depend on the builder's SQLite version. Keep their schema
    # under exact comparison, but use SQLite's integrity check for a differing empty payload.
    for index in ("messages_fts", "messages_fts_trigram"):
        shadow = index + "_data"
        if actual["tables"].get(shadow) != expected["tables"][shadow]:
            with closing(sqlite3.connect(root / "state.db")) as db:
                db.execute(f"insert into {index}({index}) values('integrity-check')")
                assert db.execute(f"select count(*) from {index}_docsize").fetchone() == (0,)
            owned.remove(shadow)
    created = [
        harness.Owned(CACHE),
        harness.Owned("state.db", objects=objects, tables=owned, pragmas=["*"], metadata=True),
    ]
    assert {
        field.key for field in harness.generated(lineage, after) if field.path == "state.db" and field.table
    } == {
        "store_instance_id",
        "store_created_at_utc",
        "db_file_generation",
    }
    harness.assert_owned_matches(root, lineage, after, owned=created, created=True, run=(start, end))
    assert set(actual["tables"]) == set(expected["tables"]) - {"delivery_obligations"}
    assert {r["name"] for r in actual["sqlite_master"]} == set(objects)
    harness.assert_rest_untouched(
        root, "fresh-" + before, before, owned=[harness.Owned("state.db"), harness.Owned(CACHE), *ENGINE]
    )
    # The harness validates a positive ID; v0.23.1:hermes_state.py:1193-1224 derives the exact value.
    token = next(
        r["value"] for r in actual["tables"]["state_meta"]["rows"] if r["key"] == "db_file_generation"
    )
    assert _pragmas(root / "state.db")["application_id"] == ((int(token[:8], 16) & 0x7FFFFFFF) or 1)
    assert execute(root, migration) == [True]


@pytest.mark.parametrize("lineage", ["0.20.0", "0.23.0", "fresh-0.21.1"])
@pytest.mark.parametrize("release", RELEASES[RELEASES.index(TARGET) :])
def test_later(tmp_path: Path, lineage: str, release: str) -> None:
    root = harness.stage(lineage, release, tmp_path)
    paths = [*root.rglob("state.db"), *root.rglob("schema_columns.json")]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    assert execute(root) == [True] * len(discover(root).homes)
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths] == before


def test_recovery(tmp_path: Path) -> None:
    lineage = "0.23.0"
    root = harness.stage(lineage, SOURCE, tmp_path / "input")
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_state_open import execute,Path,sys; execute(Path(sys.argv[1]))",
            str(root),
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
    recovered = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert recovered and recovered.outcome == "completed"
    _compare(root, lineage)


def test_registration() -> None:
    assert registry.coverage()[TARGET].implemented_passes.count("state-open") == 1
    assert set(SLOTS) <= set(registry.coverage()[TARGET].implemented_slots)


@pytest.mark.parametrize("stamp", [24, 34])
def test_unknown_or_outside_scope(tmp_path: Path, stamp: int | None) -> None:
    root = tmp_path / "home"
    root.mkdir()
    path = root / "state.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("create table unrelated(x)")
        if stamp is not None:
            db.execute("create table schema_version(version integer)")
            db.execute("insert into schema_version values(?)", (stamp,))
    before = path.read_bytes()
    assert execute(root) == [True]
    assert before == path.read_bytes()
    assert not (root / CACHE).exists()


def test_configured_delete_and_cache_repair(tmp_path: Path) -> None:
    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_text("database:\n  journal_mode: delete\n", encoding="utf-8")
    assert execute(root) == [False]
    db = root / "state.db"
    assert _pragmas(db)["journal_mode"] == "delete"
    image = (root / CACHE).read_bytes()
    (root / CACHE).write_bytes(b"{")
    assert execute(root) == [False]
    assert (root / CACHE).read_bytes() == image
    assert execute(root) == [True]


def test_legacy_columns_and_rebuild(tmp_path: Path) -> None:
    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_text("database:\n  journal_mode: delete\n", encoding="utf-8")
    path = root / "state.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE schema_version(version INTEGER);
        INSERT INTO schema_version VALUES (29);
        CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT, started_at REAL, title TEXT,
          parent_session_id TEXT);
        INSERT INTO sessions VALUES ('a','cli',0,'topic',NULL),('b','cli',1,'topic',NULL);
        CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,
          timestamp REAL,tool_calls TEXT);
        INSERT INTO messages VALUES (1,'a','user','example',0,NULL),(5000,'b','user','other',1,NULL);
        CREATE TABLE session_model_usage(session_id TEXT,model TEXT,PRIMARY KEY(session_id,model));
        INSERT INTO session_model_usage VALUES ('a','m');
        CREATE TRIGGER check_sequence BEFORE UPDATE ON schema_version
        WHEN EXISTS (SELECT 1 FROM messages WHERE message_uid IS NULL)
        BEGIN SELECT RAISE(ABORT,'published version too soon'); END;
        """)
    path.chmod(0o644)
    assert execute(root) == [False]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("select version from schema_version").fetchone() == (33,)
        assert db.execute("select count(distinct message_uid) from messages").fetchone() == (2,)
        assert list(db.execute("select title from sessions order by id")) == [("topic",), ("topic #2",)]
        assert db.execute(
            "select task from session_model_usage indexed by idx_session_model_usage_model"
        ).fetchone() == ("",)
        assert db.execute("select rowid from messages_fts where messages_fts match 'example'").fetchall() == [
            (1,)
        ]
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
    before = path.read_bytes()
    assert execute(root) == [True]
    assert before == path.read_bytes()
