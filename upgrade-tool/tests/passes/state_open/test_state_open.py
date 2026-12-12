"""Exercise the complete target sequence through the real overlay, including recovery."""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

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
ONLY = Registry({TARGET: {"state-open": SLOTS}}, plan.PASSES, {"state-open": BINDING}, VARIANTS)
MIGRATION = api.Migration(SOURCE, TARGET, ONLY.steps(TARGET), holds=HOLDS)


def execute(root: Path) -> list[bool]:
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [MIGRATION], reporter=reporter, evidence=detect(installation))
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


def _compare(root: Path, lineage: str, tmp_path: Path) -> None:
    # DRIVER.md:1652-1657 runs room-open and room-policy independently on this same file.
    other = {
        "hosted_room_owed_revokes",
        "hosted_room_policy_events",
        "hosted_room_policy_threads",
        "hosted_room_policy_transcript_state",
    }
    differences = harness.compare(root, lineage, TARGET, data=["state.db"])
    if lineage.startswith("fresh-"):
        assert not differences
    else:
        # DRIVER.md:1670 calls _ensure_display_order. Compare the intermediate identities instead:
        # the display_kind trigger invalidates the refused head, and only display-read rekeys tools.
        original = harness.expected(lineage, SOURCE)
        wanted = harness.expected(lineage, TARGET)
        actual = harness.snapshot(root)
        for path in ("state.db", "profiles/fixture/state.db"):
            assert [r for r in actual[path]["sqlite_master"] if r["tbl_name"] in other] == [
                r for r in original[path]["sqlite_master"] if r["tbl_name"] in other
            ]
            for table in other:
                assert actual[path]["tables"].get(table) == original[path]["tables"].get(table)
            before = {r["id"]: r for r in original[path]["tables"]["messages"]["rows"]}
            rows = []
            for row in wanted[path]["tables"]["messages"]["rows"]:
                if row["display_kind"] == "content_refused":
                    assert row["display_identity"] == before[row["id"]]["display_identity"]
                    row = {**row, "display_identity": None}
                elif row["role"] == "assistant" and row["tool_calls"]:
                    row = {**row, "display_identity": before[row["id"]]["display_identity"]}
                rows.append(row)
            assert sorted(actual[path]["tables"]["messages"]["rows"], key=lambda r: r["id"]) == sorted(
                rows, key=lambda r: r["id"]
            )
    unexpected = [
        d
        for d in differences
        if not ("::" in d and (d.split("::", 1)[1].split()[0] in other or "::messages only " in d))
    ]
    assert not unexpected, "\n".join(unexpected)
    assert not harness.compare(root, lineage, TARGET, data=[CACHE])
    reference = harness.stage(lineage, TARGET, tmp_path / "reference")
    for path in reference.rglob("state.db"):
        assert _pragmas(root / path.relative_to(reference)) == _pragmas(path)


@pytest.mark.parametrize("lineage,before,after", harness.pairs(TARGET))
def test_golden(lineage: str, before: str, after: str, tmp_path: Path) -> None:
    root = harness.stage(lineage, before, tmp_path / "input")
    assert execute(root) == [False] * len(discover(root).homes)
    _compare(root, lineage, tmp_path)
    assert execute(root) == [True] * len(discover(root).homes)


def test_create(tmp_path: Path) -> None:
    lineage = "fresh-" + TARGET
    root = harness.stage("fresh-" + SOURCE, SOURCE, tmp_path / "input")
    (root / "state.db").unlink()
    (root / CACHE).unlink()
    start = datetime.now(UTC)
    assert execute(root) == [False]
    end = datetime.now(UTC)
    expected = harness.expected(lineage, TARGET)["state.db"]
    actual = harness.snapshot(root)["state.db"]
    assert not harness.compare(root, lineage, TARGET, data=[CACHE])

    # The seed also calls delivery-ledger (DRIVER.md:1651); seed identities have no masks.
    differences = harness.compare(root, lineage, TARGET, data=["state.db"])
    # The bytes of an EMPTY FTS5 index (its structure record) depend on the SQLite library that
    # created it; a host whose library differs from the reference builder's is checked below by
    # the index's own integrity check instead of byte equality.
    shadow = ("messages_fts_data", "messages_fts_trigram_data")
    assert all(
        d.startswith(("state.db::delivery_obligations DDL/", "state.db::state_meta only "))
        or d.startswith(tuple(f"state.db::{name} only " for name in shadow))
        for d in differences
    ), differences

    def owned(name: str) -> bool:
        return name != "delivery_obligations"

    assert actual["sqlite_master"] == [row for row in expected["sqlite_master"] if owned(row["tbl_name"])]
    if harness.compare_modes():
        assert actual.get("mode") == expected.get("mode")
    assert set(actual["tables"]) == {t for t in expected["tables"] if owned(t)}
    for table, data in actual["tables"].items():
        if table in shadow and data != expected["tables"][table]:
            with closing(sqlite3.connect(root / "state.db")) as db:
                index = table.removesuffix("_data")
                db.execute(f"insert into {index}({index}) values('integrity-check')")
                assert db.execute(f"select count(*) from {index}_docsize").fetchone() == (0,)
        elif table != "state_meta":
            assert data == expected["tables"][table], table

    def keys(entry: dict) -> dict:
        return {r["key"]: r["value"] for r in entry["tables"]["state_meta"]["rows"]}

    result = keys(actual)
    assert result.keys() == keys(expected).keys()
    for key in ("fts_storage_version", "legacy_refusal_repair", "message_uid_backfill"):
        assert result[key] == keys(expected)[key]
    assert UUID(result["store_instance_id"]).version == 4
    assert start <= datetime.fromisoformat(result["store_created_at_utc"]) <= end
    token = result["db_file_generation"]
    assert UUID(hex=token).version == 4
    pragmas = _pragmas(root / "state.db")
    reference = harness.stage(lineage, TARGET, tmp_path / "reference")
    assert pragmas == {
        **_pragmas(reference / "state.db"),
        "application_id": (int(token[:8], 16) & 0x7FFFFFFF) or 1,
    }
    assert execute(root) == [True]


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
    _compare(root, lineage, tmp_path)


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
