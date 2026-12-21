"""The first supported writable open, from schema 25 to schema 25."""

import os
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from sqlite3 import connect
from unittest.mock import Mock

import harness
import pytest
from test_0_23_2 import _assert_later, _image
from test_moved import migration
from test_review_regressions import Store
from test_state_open import CACHE, ENGINE, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, run

SOURCE = "0.20.0"
TARGET = "0.20.1"


@pytest.mark.parametrize("lineage,before,after", harness.pass_pairs("state-open", TARGET))
def test_first_open(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    count = len(discover(root).homes)
    assert execute(root, move) == [False] * count
    owned = [
        harness.Owned("cache"),
        harness.Owned(CACHE),
        harness.Owned(
            "state.db",
            objects=["sessions"],
            columns={"sessions": ["title_source", "last_read_at"]},
        ),
    ]
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *ENGINE])
    assert execute(root, move) == [True] * count


def test_new_database_gets_floor_stamp(tmp_path: Path) -> None:
    assert execute(tmp_path, migration(SOURCE, TARGET)) == [False]
    assert Store(tmp_path / "state.db").execute("SELECT version FROM schema_version") == [(25,)]
    oracle = harness.expected("fresh-0.20.1", TARGET)["state.db"]
    live = harness.snapshot(tmp_path)["state.db"]
    objects = [r["name"] for r in oracle["sqlite_master"] if r["tbl_name"] != "delivery_obligations"]
    tables = set(oracle["tables"]) - {"delivery_obligations", "state_meta"}
    assert Store(tmp_path / "state.db").execute("SELECT key,value FROM state_meta") == [
        ("fts_storage_version", "1"),
    ]
    for index in ("messages_fts", "messages_fts_trigram"):
        shadow = index + "_data"
        if live["tables"][shadow] != oracle["tables"][shadow]:
            with closing(connect(tmp_path / "state.db")) as db:
                db.execute(f"INSERT INTO {index}({index}) VALUES ('integrity-check')")
                assert db.execute(f"SELECT count(*) FROM {index}_docsize").fetchone() == (0,)
            tables.remove(shadow)
    # This release has no store UUID, creation timestamp or generation stamp.
    assert not [field for field in harness.generated("fresh-0.20.1", TARGET) if field.path == "state.db"]
    harness.assert_owned_matches(
        tmp_path,
        "fresh-0.20.1",
        TARGET,
        owned=[
            harness.Owned(CACHE),
            harness.Owned("state.db", objects=objects, tables=tables, pragmas=["*"], metadata=True),
        ],
    )
    _assert_later(tmp_path, migration(SOURCE, TARGET))


@pytest.mark.parametrize("before,after", list(pairwise(RELEASES[: RELEASES.index("0.21.3") + 1]))[1:])
def test_new_store_other_early_targets(tmp_path: Path, before: str, after: str) -> None:
    lineage = f"fresh-{after}"
    move = migration(before, after)
    start = datetime.now(UTC)
    assert execute(tmp_path, move) == [False]
    end = datetime.now(UTC)
    oracle = harness.expected(lineage, after)["state.db"]
    actual = harness.snapshot(tmp_path)["state.db"]
    foreign_tables = {"delivery_obligations"}
    # These lazy stores are also touched by the all-passes fixture, not SessionDB's declarations.
    foreign_tables |= {name for name in oracle["tables"] if name.startswith("hosted_room")}
    assert set(actual["tables"]) == set(oracle["tables"]) - foreign_tables
    tables = set(actual["tables"]) - {"state_meta"}
    objects = [r["name"] for r in oracle["sqlite_master"] if r["tbl_name"] not in foreign_tables]
    for index in ("messages_fts", "messages_fts_trigram"):
        shadow = index + "_data"
        if actual["tables"][shadow] != oracle["tables"][shadow]:
            with closing(connect(tmp_path / "state.db")) as db:
                db.execute(f"INSERT INTO {index}({index}) VALUES ('integrity-check')")
                assert db.execute(f"SELECT count(*) FROM {index}_docsize").fetchone() == (0,)
            tables.remove(shadow)
    generated = {
        field.key for field in harness.generated(lineage, after) if field.path == "state.db" and field.table
    }
    wanted = (
        {"store_instance_id", "store_created_at_utc"}
        if RELEASES.index(after) >= RELEASES.index("0.21.0")
        else set()
    )
    if RELEASES.index(after) >= RELEASES.index("0.21.1"):
        wanted.add("db_file_generation")
    assert generated == wanted
    keys = wanted | {"fts_storage_version"}
    if RELEASES.index(after) >= RELEASES.index("0.21.1"):
        keys.add("fts_tool_full_content_high_water")
    assert {row["key"] for row in actual["tables"]["state_meta"]["rows"]} == keys
    harness.assert_owned_matches(
        tmp_path,
        lineage,
        after,
        owned=[
            harness.Owned(CACHE),
            harness.Owned(
                "state.db",
                objects=objects,
                tables=tables,
                pragmas=["*"],
                metadata=True,
                rows={"state_meta": lambda row: row["key"] in keys},
            ),
        ],
        created=True,
        run=(start, end),
    )
    _assert_later(tmp_path, move)


@pytest.mark.parametrize("release", RELEASES[RELEASES.index(TARGET) :])
def test_later_floor(tmp_path: Path, release: str) -> None:
    move = migration(SOURCE, TARGET)
    for lineage in harness.lineages():
        if RELEASES.index(lineage.seed) <= RELEASES.index(release):
            _assert_later(harness.stage(lineage.name, release, tmp_path / lineage.name), move)


def test_floor_title_and_routing_repair(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.20.0", SOURCE, tmp_path)
    store = Store(root / "state.db")
    store.executescript("""
        DROP INDEX idx_sessions_title_unique;
        INSERT INTO sessions(id,source,started_at,title) VALUES
            ('older','cli',0,'dup'),('newer','cli',1,'dup');
        DROP TABLE gateway_routing;
        CREATE TABLE gateway_routing(scope TEXT, session_key TEXT, entry_json TEXT,
                                     updated_at REAL, custom TEXT);
        INSERT INTO gateway_routing VALUES
            (NULL,'route','{"older":1}',1,'extension'),
            ('','route','{"latest":1}',4,'extension'),
            (NULL,'other','{}',2,'extension');
        """)
    move = migration(SOURCE, TARGET)
    assert execute(root, move) == [False]
    assert store.execute("SELECT title FROM sessions ORDER BY rowid") == [(None,), ("dup",)]
    assert store.execute(
        "SELECT scope,session_key,entry_json,updated_at FROM gateway_routing ORDER BY session_key"
    ) == [
        ("", "other", "{}", 2.0),
        ("", "route", '{"latest":1}', 4.0),
    ]
    assert store.execute("SELECT name FROM pragma_table_info('gateway_routing') WHERE name='custom'") == []
    _assert_later(root, move)


def test_existing_floor_mode_unchanged(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.20.0", SOURCE, tmp_path)
    main = root / "state.db"
    previous_mode = main.stat().st_mode
    move = migration(SOURCE, TARGET)
    assert execute(root, move) == [False]
    assert main.stat().st_mode == previous_mode
    before = _image(main)
    assert execute(root, move) == [True]
    assert _image(main) == before


def test_floor_commit_recovery(tmp_path: Path) -> None:
    lineage = "fresh-0.20.0"
    root = harness.stage(lineage, SOURCE, tmp_path)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; from test_floor import migration,execute; "
            "execute(Path(sys.argv[1]),migration('0.20.0','0.20.1'))",
            str(root),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=120,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
    harness.assert_owned_matches(root, lineage, TARGET, owned=[harness.Owned(CACHE)])
    _assert_later(root, migration(SOURCE, TARGET))


def test_floor_does_not_replace_headerless_store(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.20.0", SOURCE, tmp_path)
    main = root / "state.db"
    main.write_bytes(b"not an empty SQLite database")
    before = _image(main)
    installation = discover(root)
    with pytest.raises(MigrationRolledBackError, match=r"Q01: Cannot open headerless state\.db"):
        run(
            installation,
            [migration(SOURCE, TARGET)],
            reporter=Mock(spec=Reporter),
            evidence=detect(installation),
        )
    assert _image(main) == before
