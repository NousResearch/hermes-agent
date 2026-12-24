"""Final patch releases carry the same writable open and recovery policy."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import harness
import pytest
from harness import CATALOGUE
from test_0_23_2 import _assert_later, _image
from test_damage import apply
from test_moved import migration
from test_review_regressions import Store
from test_state_open import ENGINE, assert_created, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.lib.writers import WINDOWS
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.state_open import BINDING, HOLDS, VARIANTS

TARGETS = (("1.0.0", "1.0.1"), ("1.0.1", "1.0.2"))
PAIRS = [p for _, t in TARGETS for p in harness.pass_pairs("state-open", t)]


@pytest.mark.parametrize("lineage,before,after", PAIRS)
def test_golden(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    _assert_later(root, move)
    harness.assert_owned_matches(root, lineage, after, owned=[])
    harness.assert_rest_untouched(root, lineage, before, owned=ENGINE)
    _assert_later(root, move)


@pytest.mark.parametrize("before,after", TARGETS)
def test_create(tmp_path: Path, before: str, after: str) -> None:
    assert_created(tmp_path, before, after, migration(before, after))


@pytest.mark.parametrize(
    "before,after,release",
    [
        ("1.0.0", "1.0.1", "1.0.1"),
        ("1.0.0", "1.0.1", "1.0.2"),
        ("1.0.1", "1.0.2", "1.0.2"),
    ],
)
def test_later(tmp_path: Path, before: str, after: str, release: str) -> None:
    move = migration(before, after)
    for lineage in harness.lineages():
        if RELEASES.index(lineage.seed) <= RELEASES.index(release):
            _assert_later(harness.stage(lineage.name, release, tmp_path / lineage.name), move)


@pytest.mark.parametrize("raw", [b"", b"not a SQLite header"])
def test_last_writer_quarantines_headerless(tmp_path: Path, raw: bytes) -> None:
    main = tmp_path / "state.db"
    main.write_bytes(raw)
    move = migration("1.0.1", "1.0.2")
    (entry,) = apply(tmp_path, move).owed
    backups = list(tmp_path.glob("state.db.*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == raw
    assert entry.kind == "damaged" and entry.message.startswith("Q01:") and backups[0].name in entry.message
    assert Store(main).execute("SELECT version FROM schema_version") == [(35,)]
    assert execute(tmp_path, move) == [True]


def test_last_writer_holds_malformed_catalog_until_repair_supported(tmp_path: Path) -> None:
    profile = tmp_path / "profiles" / "broken"
    profile.mkdir(parents=True)
    main = profile / "state.db"
    Store(main).executescript("""
        CREATE TABLE data(id INTEGER PRIMARY KEY,payload TEXT);
        INSERT INTO data VALUES(1,'survive');
        PRAGMA writable_schema=ON;
        INSERT INTO sqlite_master(type,name,tbl_name,rootpage,sql)
            SELECT type,name,tbl_name,rootpage,sql FROM sqlite_master WHERE name='data';
        PRAGMA writable_schema=OFF;
        """)
    before = _image(main)
    result = apply(tmp_path, migration("1.0.1", "1.0.2"))
    assert len(result.owed) == 1
    assert result.owed[0].kind == "held"
    assert "snapshot repair unavailable" in result.owed[0].message
    assert _image(main) == before
    assert list(profile.iterdir()) == [main]


@pytest.mark.parametrize("occupied_suffix", ["-wal", "-journal"])
def test_quarantine_reserves_backup_family_and_moves_wal_shm_but_not_rollback_journal(
    tmp_path, occupied_suffix,
):
    root = tmp_path / "home"
    root.mkdir()
    # Capture an actual SQLite WAL and SHM while the connection has uncheckpointed pages.
    old = tmp_path / "wal-source.db"
    with closing(sqlite3.connect(old, autocommit=True)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute("CREATE TABLE retained(x)")
        db.execute("INSERT INTO retained VALUES(1)")
        sidecars = {suffix: old.with_name(old.name + suffix).read_bytes() for suffix in ("-wal", "-shm")}
    (root / "state.db").write_bytes(b"not sqlite")
    for suffix, payload in sidecars.items():
        (root / ("state.db" + suffix)).write_bytes(payload)
    (root / "state.db-journal").write_bytes(bytes(1024))
    occupied = root / f"state.db.notadb-20250101-000000-77.bak{occupied_suffix}"
    occupied.write_bytes(b"earlier recovery evidence")
    # Fixed machine clock/PID pin the destination. Q05 reserves the family; the tagged
    # v1.0.2:_state/dbfile.py:689-704 would reserve just the main and never move -journal.
    machine = replace(Machine.current(), platform=WINDOWS, now=fixed_clock, local_zone=UTC, pid=77)
    only = Registry(
        plan.PLANS, plan.PASSES, {"state-open": replace(BINDING, machine=machine)}, VARIANTS, **CATALOGUE,
    )
    (entry,) = apply(root, Migration("1.0.1", "1.0.2", only.steps("1.0.2"), holds=HOLDS["1.0.2"])).owed
    backup = root / "state.db.notadb-20250101-000000-77-1.bak"
    assert entry.kind == "damaged" and entry.message.startswith("Q01:") and backup.name in entry.message
    assert backup.read_bytes() == b"not sqlite"
    assert occupied.read_bytes() == b"earlier recovery evidence"
    for suffix, payload in sidecars.items():
        assert backup.with_name(backup.name + suffix).read_bytes() == payload
    assert not backup.with_name(backup.name + "-journal").exists()


def fixed_clock():
    return datetime(2025, 1, 1, tzinfo=UTC)
