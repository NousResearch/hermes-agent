"""The three opens that retain the native CJK family and use version 32."""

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
from harness import CATALOGUE
from test_state_open import ENGINE, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.state_open import BINDING, HOLDS, VARIANTS

TARGETS = ("0.23.0", "0.22.7", "0.22.6")


def migration(before: str, after: str) -> Migration:
    only = Registry(plan.PLANS, plan.PASSES, {"state-open": BINDING}, VARIANTS, **CATALOGUE)
    # Only this pass runs, so only its own notices are judged: another pass's row reports work that is not
    # done here (H08: the golden homes hold legacy Relay exporter lines).
    rows = tuple(n for n in registry.notices(after) if plan.NOTICES[n.id][1] == "state-open")
    return Migration(before, after, only.steps(after), holds=HOLDS[after], notices=rows)


@pytest.mark.parametrize("lineage,before,after", [p for t in TARGETS for p in harness.pairs(t)])
def test_golden(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    # All three targets carry the same declarations, layout and stamp as their predecessors.
    # The driver seeds native C only when the tokenizer is available; none of these pairs has it.
    # A healthy source has no open-owned delta, so prove the entire source remains unchanged.
    move = migration(before, after)
    files = _files(root)
    assert all(execute(root, move))
    assert _files(root) == files
    assert all(execute(root, move))
    harness.assert_owned_matches(
        root,
        lineage,
        after,
        owned=[
            harness.Owned("cache/schema_columns.json"),
            harness.Owned(
                "state.db",
                objects=[
                    "idx_session_admissions_cron_request",
                    "idx_sessions_local_created_started",
                    "messages_transcript_revision_update",
                ],
                tables=["schema_version"],
                columns={"sessions": ["transcript_revision"]},
                pragmas=["*"],
                metadata=True,
            ),
        ],
    )
    harness.assert_rest_untouched(root, lineage, before, owned=ENGINE)


def test_dormant_version_31_advances_without_33_trigger(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.22.1", "0.22.1", tmp_path)
    assert execute(root, migration("0.22.7", "0.23.0")) == [False]
    with closing(sqlite3.connect(root / "state.db")) as db:
        assert db.execute("SELECT version FROM schema_version").fetchall() == [(32,)]
        assert db.execute("SELECT transcript_revision FROM sessions").fetchall() == []
        assert (
            db.execute("SELECT 1 FROM sqlite_schema WHERE name='messages_display_revision_update'").fetchone()
            is None
        )
    assert execute(root, migration("0.22.7", "0.23.0")) == [True]


def _previous(target: str) -> str:
    return RELEASES[RELEASES.index(target) - 1]


def _files(root: Path) -> dict:
    paths = [*root.rglob("state.db*"), *root.rglob("schema_columns.json")]
    return {p.relative_to(root): (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in paths}


@pytest.mark.parametrize(
    "target,lineage,release",
    [
        (target, lineage, release)
        for target in TARGETS
        for lineage in ("0.20.0", "0.22.6", "fresh-0.21.1")
        for release in RELEASES[RELEASES.index(target) :]
    ],
)
def test_later(tmp_path: Path, target: str, lineage: str, release: str) -> None:
    root = harness.stage(lineage, release, tmp_path)
    files = _files(root)
    assert all(execute(root, migration(_previous(target), target)))
    assert _files(root) == files


@pytest.mark.parametrize("target", TARGETS)
def test_created(tmp_path: Path, target: str) -> None:
    before = _previous(target)
    root = harness.stage(f"fresh-{before}", before, tmp_path)
    (root / "state.db").unlink()
    cache = "cache/schema_columns.json"
    (root / cache).unlink()
    move = migration(before, target)
    start = datetime.now(UTC)
    assert execute(root, move) == [False]
    end = datetime.now(UTC)
    lineage = f"fresh-{target}"
    expected = harness.expected(lineage, target)["state.db"]
    actual = harness.snapshot(root)["state.db"]
    # Delivery DDL is a later driver call, not part of this open.
    objects = {row["name"] for row in expected["sqlite_master"] if row["tbl_name"] != "delivery_obligations"}
    tables = set(expected["tables"]) - {"delivery_obligations"}
    assert set(actual["tables"]) == tables
    assert {row["name"] for row in actual["sqlite_master"]} == objects
    for name in ("messages_fts", "messages_fts_trigram"):
        shadow = name + "_data"
        if actual["tables"][shadow] != expected["tables"][shadow]:
            with closing(sqlite3.connect(root / "state.db")) as db:
                db.execute(f"INSERT INTO {name}({name}) VALUES ('integrity-check')")
                assert db.execute(f"SELECT count(*) FROM {name}_docsize").fetchone() == (0,)
            tables.remove(shadow)
    harness.assert_owned_matches(
        root,
        lineage,
        target,
        created=True,
        run=(start, end),
        owned=[
            harness.Owned(cache),
            harness.Owned("state.db", objects=objects, tables=tables, pragmas=["*"], metadata=True),
        ],
    )
    token = next(
        r["value"] for r in actual["tables"]["state_meta"]["rows"] if r["key"] == "db_file_generation"
    )
    assert actual["pragmas"]["application_id"] == ((int(token[:8], 16) & 0x7FFFFFFF) or 1)
    harness.assert_rest_untouched(
        root,
        f"fresh-{before}",
        before,
        owned=[harness.Owned("state.db"), harness.Owned(cache), *ENGINE],
    )
    assert execute(root, move) == [True]


@pytest.mark.parametrize("target", TARGETS)
def test_recovery(tmp_path: Path, target: str) -> None:
    root = harness.stage("fresh-0.22.1", "0.22.1", tmp_path)
    before = _previous(target)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_0_22_6 import *; execute(Path(sys.argv[1]), migration(*sys.argv[2:]))",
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
    recovered = recover(discover(root), reporter=Mock(spec=Reporter))
    assert recovered and recovered.outcome == "completed"
    harness.assert_owned_matches(
        root,
        "fresh-0.22.1",
        target,
        owned=[
            harness.Owned("cache/schema_columns.json"),
            harness.Owned(
                "state.db",
                objects=[
                    "sessions",
                    "idx_session_admissions_cron_request",
                    "idx_sessions_local_created_started",
                    "messages_transcript_revision_update",
                ],
                tables=["schema_version"],
                columns={"sessions": ["transcript_revision"]},
            ),
        ],
    )
    assert execute(root, migration(before, target)) == [True]


def test_newer_reference_cache_is_not_a_veto(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.22.1", "0.22.1", tmp_path / "old")
    newer = harness.stage("fresh-0.23.2", "0.23.2", tmp_path / "newer")
    rel = Path("cache/schema_columns.json")
    (root / rel).write_bytes((newer / rel).read_bytes())
    cache = _files(root)[rel]
    assert execute(root, migration("0.22.7", "0.23.0")) == [False]
    assert _files(root)[rel] == cache
    with closing(sqlite3.connect(root / "state.db")) as db:
        assert db.execute("SELECT version FROM schema_version").fetchall() == [(32,)]
    assert execute(root, migration("0.22.7", "0.23.0")) == [True]


@pytest.mark.parametrize("real_shadow", [True, False])
def test_legacy_orphan_cleanup_preserves_unknown_shadow(tmp_path: Path, real_shadow: bool) -> None:
    root = harness.stage("fresh-0.23.0", "0.23.0", tmp_path)
    with closing(sqlite3.connect(root / "state.db")) as db, db:
        shape = "id INTEGER PRIMARY KEY,sz BLOB" if real_shadow else "my_data TEXT"
        db.execute(f"CREATE TABLE messages_fts_cjk_docsize({shape})")
        db.execute(
            "INSERT INTO messages_fts_cjk_docsize VALUES (1,x'01')"
            if real_shadow
            else "INSERT INTO messages_fts_cjk_docsize VALUES ('keep')"
        )
    installation = discover(root)
    move = migration("0.22.7", "0.23.0")
    result = run(installation, [move], reporter=Mock(spec=Reporter), evidence=detect(installation))
    with closing(sqlite3.connect(root / "state.db")) as db:
        left = db.execute("SELECT 1 FROM sqlite_schema WHERE name='messages_fts_cjk_docsize'").fetchone()
        assert bool(left) is not real_shadow
        if left:
            assert db.execute("SELECT my_data FROM messages_fts_cjk_docsize").fetchall() == [("keep",)]
    if real_shadow:
        assert not result.owed
        assert execute(root, move) == [True]
    else:
        assert any(o.message.startswith("F04:") for o in result.owed)


def test_foreign_table_without_triggers_needs_no_native_work(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.23.0", "0.23.0", tmp_path)
    with closing(sqlite3.connect(root / "state.db")) as db, db:
        db.execute("CREATE TABLE messages_fts_cjk(unavailable)")
        db.execute("INSERT INTO state_meta VALUES ('fts_cjk_rebuild_high_water','8')")
        db.execute("INSERT INTO state_meta VALUES ('fts_cjk_rebuild_progress','4')")
    files = _files(root)
    installation = discover(root)
    result = run(
        installation,
        [migration("0.22.7", "0.23.0")],
        reporter=Mock(spec=Reporter),
        evidence=detect(installation),
    )
    assert _files(root) == files
    assert not result.owed


@pytest.mark.parametrize("bad", [b"", b"not sqlite"])
def test_headerless_family_is_quarantined_before_fresh_version(tmp_path: Path, bad: bytes) -> None:
    (tmp_path / "state.db").write_bytes(bad)
    (tmp_path / "state.db-wal").write_bytes(b"old sidecar")
    install = discover(tmp_path)
    move = migration("0.22.7", "0.23.0")
    report = run(install, [move], reporter=Mock(spec=Reporter), evidence=detect(install))
    kind = "zeroed" if not bad else "notadb"
    [backup] = tmp_path.glob(f"state.db.{kind}-*.bak")
    (entry,) = report.owed
    assert entry.kind == "damaged" and entry.message.startswith("Q01:") and backup.name in entry.message
    assert backup.read_bytes() == bad
    assert backup.with_name(backup.name + "-wal").read_bytes() == b"old sidecar"
    with closing(sqlite3.connect(tmp_path / "state.db")) as db:
        assert db.execute("SELECT version FROM schema_version").fetchall() == [(32,)]
