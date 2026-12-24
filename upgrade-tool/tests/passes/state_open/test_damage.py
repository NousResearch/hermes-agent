"""Exercise pre-migration home guards, member publication vetoes and deterministic creation."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
from harness import CATALOGUE
from test_state_open import CACHE, MIGRATION, SOURCE, TARGET

from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.lib.writers import WINDOWS
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.state_open import BINDING, HOLDS, VARIANTS


def apply(root: Path, migration: api.Migration = MIGRATION):
    evidence = Mock(spec=api.Evidence)
    evidence.later_than.return_value = False
    evidence.level.return_value = None
    return run(discover(root), [migration], reporter=Mock(spec=api.Reporter), evidence=evidence)


def fixed(*, trigram: bool = True) -> api.Migration:
    ids = iter(["0" * 12 + "4000" + "8" + "1" * 15, "0123456789ab4def8123456789abcdef"])
    machine = Machine(
        "win32",
        WINDOWS,
        lambda: datetime(2025, 1, 1, tzinfo=UTC),
        UTC,
        ids.__next__,
        "S-1-0-0",
        "fixture",
        lambda path: "",
        (3, 51, 3),
        True,
        trigram,
        77,
    )
    only = Registry(
        plan.PLANS,
        plan.PASSES,
        {"state-open": replace(BINDING, machine=machine)},
        VARIANTS,
        {"state-open": HOLDS},
        **CATALOGUE,
    )
    return api.Migration(SOURCE, TARGET, only.complete_steps(TARGET), holds=only.holds(TARGET))


def test_newer_ladder_even_without_evidence(tmp_path: Path) -> None:
    root = tmp_path / "home"
    root.mkdir()
    path = root / "state.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(
            "create table schema_version(version integer);insert into schema_version values(34);"
        )
    before = path.read_bytes()
    assert not apply(root).owed
    assert path.read_bytes() == before and not (root / CACHE).exists()


def test_windows_shaped_and_fixed(tmp_path: Path) -> None:
    images = []
    for name in ("one", "two"):
        root = tmp_path / name
        root.mkdir()
        assert not apply(root, fixed()).owed
        with closing(sqlite3.connect(root / "state.db")) as db:
            meta = dict(db.execute("select * from state_meta"))
            assert meta["store_created_at_utc"] == "2025-01-01T00:00:00+00:00"
            assert meta["store_instance_id"] == "00000000-0000-4000-8111-111111111111"
            assert db.execute("pragma application_id").fetchone() == (0x01234567,)
        images.append(((root / "state.db").read_bytes(), (root / CACHE).read_bytes()))
    assert images[0] == images[1]


@pytest.mark.parametrize("bad", [b"", b"not sqlite"])
def test_q01_quarantine(tmp_path: Path, bad: bytes) -> None:
    root = tmp_path / "home"
    root.mkdir()
    (root / "state.db").write_bytes(bad)
    (root / "state.db-wal").write_bytes(b"old sidecar")
    (entry,) = apply(root, fixed()).owed
    kind = "zeroed" if not bad else "notadb"
    backup = root / f"state.db.{kind}-20250101-000000-77.bak"
    assert entry.kind == "damaged" and entry.message.startswith("Q01:") and backup.name in entry.message
    assert backup.read_bytes() == bad
    assert backup.with_name(backup.name + "-wal").read_bytes() == b"old sidecar"
    with closing(sqlite3.connect(root / "state.db")) as db:
        assert db.execute("select version from schema_version").fetchone() == (33,)


def test_q01_profile_is_held_before_any_step(tmp_path: Path) -> None:
    root = tmp_path / "home"
    profile = root / "profiles" / "broken"
    profile.mkdir(parents=True)
    damaged = b"SQLite format 3\0" + bytes(500)
    (profile / "state.db").write_bytes(damaged)
    migration = registry.migration(SOURCE, TARGET)
    q01 = [hold for hold in migration.holds if hold.id == "Q01"]
    assert len(q01) == 1 and q01[0] in HOLDS[TARGET]
    seen = []

    def unrelated_hold(home):
        seen.append((home.id, "hold"))
        return None

    def sentinel_needed(ctx):
        seen.append((ctx.home.id, "step"))
        assert "profile:broken" in ctx.held
        return True

    sentinel = api.Step("sentinel", "sentinel", "each-home", sentinel_needed, lambda ctx: None)
    migration = replace(migration, holds=(api.Hold("test-unrelated", unrelated_hold), *migration.holds),
                        steps=(sentinel, *migration.steps))
    result = apply(root, migration)
    assert ("profile:broken", "hold") in seen
    assert ("root", "step") in seen and ("profile:broken", "step") not in seen
    # Other registered passes may owe their own notices (e.g. board-open's ambient board
    # facts); this test pins only what concerns the damaged profile and Q01.
    mine = [(o.home, o.kind) for o in result.owed if o.home == "profile:broken"]
    assert mine == [("profile:broken", "held")]
    assert [o.home for o in result.owed if "Q01" in o.message] == ["profile:broken"]
    assert (profile / "state.db").read_bytes() == damaged and not (profile / CACHE).exists()
    assert (root / CACHE).is_file()


@pytest.mark.parametrize(
    ("damage", "sql"),
    [
        ("S07", "insert into state_meta values('message_uid_backfill_id','bad')"),
        ("F04", "create table messages_fts_data(private text);insert into messages_fts_data values('keep')"),
        ("F06", "create table messages_fts_cjk_data(x); create table fts_v22_trash_messages_fts_cjk_data(y)"),
    ],
)
def test_datum_hold(tmp_path: Path, damage: str, sql: str) -> None:
    root = tmp_path / "home"
    root.mkdir()
    with closing(sqlite3.connect(root / "state.db")) as db:
        db.executescript(
            """create table schema_version(version integer);insert into schema_version values(32);
        create table state_meta(key text primary key,value text);"""
            + sql
        )
    result = apply(root)
    damaged = [o for o in result.owed if o.kind == "damaged"]
    assert len(damaged) == 1 and damage in damaged[0].message
    with closing(sqlite3.connect(root / "state.db")) as db:
        assert db.execute("select version from schema_version").fetchone() == (32,)
        keys = dict(db.execute("select * from state_meta"))
        assert "legacy_refusal_repair" not in keys and "fts_storage_version" not in keys
        assert ("db_file_generation" in keys) == (damage != "S07")
        if damage == "S07":
            assert keys["message_uid_backfill_id"] == "bad" and "message_uid_backfill" not in keys
        elif damage == "F04":
            assert db.execute("select * from messages_fts_data").fetchall() == [("keep",)]
        else:
            assert db.execute(
                "select count(*) from sqlite_master where name like '%fts_cjk_data'"
            ).fetchone() == (2,)


def test_bootstrap_supersedes_high_water_missing_progress(tmp_path: Path) -> None:
    with closing(sqlite3.connect(tmp_path / "state.db")) as db:
        db.executescript("""
            CREATE TABLE schema_version(version INTEGER);
            INSERT INTO schema_version VALUES(32);
            CREATE TABLE state_meta(key TEXT PRIMARY KEY,value TEXT);
            INSERT INTO state_meta VALUES('fts_rebuild_high_water','8');
        """)
    # v0.23.1 schema:1241-1277 takes the missing-trigger bootstrap and :416-429 clears the claim.
    assert not apply(tmp_path).owed
    with closing(sqlite3.connect(tmp_path / "state.db")) as db:
        assert db.execute("SELECT version FROM schema_version").fetchall() == [(33,)]
        assert db.execute("SELECT key FROM state_meta WHERE key LIKE 'fts_rebuild_%'").fetchall() == []
        assert db.execute("SELECT value FROM state_meta WHERE key='fts_storage_version'").fetchone() == ("3",)


def test_q01_malformed_catalog_keeps_original_family(tmp_path: Path) -> None:
    profile = tmp_path / "profiles" / "broken"
    profile.mkdir(parents=True)
    store = profile / "state.db"
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE canonical(id INTEGER PRIMARY KEY, payload TEXT);
            INSERT INTO canonical VALUES (1,'keep');
            PRAGMA writable_schema=ON;
            INSERT INTO sqlite_master(type,name,tbl_name,rootpage,sql)
                SELECT type,name,tbl_name,rootpage,sql FROM sqlite_master WHERE name='canonical';
            PRAGMA writable_schema=OFF;
            """)
    before = store.read_bytes()
    with (
        closing(sqlite3.connect(store)) as db,
        pytest.raises(sqlite3.DatabaseError, match="malformed database schema"),
    ):
        db.execute("SELECT payload FROM canonical")
    result = apply(tmp_path)
    assert len(result.owed) == 1
    assert "snapshot repair unavailable" in result.owed[0].message
    assert store.read_bytes() == before
