"""The read-only integrity checks of migrate-store and the admin doors on every supported SQLite (spec 036, P1 floor).

On SQLite 3.44.6, the oldest version the provider supports, FTS5's integrity method checks its inverted index by
running ``INSERT INTO t(t) VALUES('integrity-check')``; on a read-only connection that write is refused, so
``PRAGMA quick_check`` reported every FTS5 table of a sound file as unverifiable and migrate-store stopped at the
backup's verification. These tests run on whatever SQLite the interpreter loads, never skipping by version: a sound
store with FTS5 rows passes every read-only check; a damaged b-tree page is refused on every version; a damaged FTS5
index is refused wherever the library can check FTS5 read-only, and where it cannot (the one gap, asserted as such) the
b-tree verdict still stands. Whether the running library checks FTS5 by writing is shown here on a throwaway file,
independently of the code under test. The checked files are hashed before and after: no check writes them.
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import pytest

from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.admin import V2StoreAdmin
from persistence.sqlite_v2.migrate import _backup, _checks
from persistence.sqlite_v2.migrate._preflight import identity
from persistence.sqlite_v2.migrate.errors import MigrationFailed
from tests.persistence_sqlite_v2.migrate import legacy_fixture

_REFUSED_WRITE = "attempt to write a readonly database"


def _fts5_checks_by_writing() -> bool:
    """Whether this interpreter's SQLite answers a read-only quick_check of a sound FTS5 table with a refused write."""
    work = Path(tempfile.mkdtemp(prefix="p1-floor-probe-"))
    try:
        path = work / "probe.db"
        with closing(sqlite3.connect(str(path))) as conn:
            conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
            conn.execute("INSERT INTO t(x) VALUES ('probe')")
            conn.commit()
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            rows = [r[0] for r in conn.execute("PRAGMA quick_check")]
    finally:
        shutil.rmtree(work)
    assert rows == ["ok"] or (len(rows) == 1 and _REFUSED_WRITE in rows[0]), rows
    return rows != ["ok"]


WRITES = _fts5_checks_by_writing()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hashes(*paths: Path) -> dict[str, str]:
    return {str(p): _sha(p) for p in paths}


def _raw_quick_check(path: Path) -> list[str]:
    """SQLite's own read-only answer, with nothing of the product in between."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as conn:
        return [str(r[0]) for r in conn.execute("PRAGMA quick_check")]


def _zero_page(path: Path, page: int) -> None:
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        size = conn.execute("PRAGMA page_size").fetchone()[0]
    with open(path, "r+b") as handle:
        handle.seek((page - 1) * size)
        handle.write(b"\x00" * size)


def _zero_index_root(path: Path, index: str | None = None) -> str:
    """Damage one b-tree: zero the root page of ``index`` (default: the file's first declared index); quick_check
    answers with a ``Tree`` row. Returns the index name."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        name, root = conn.execute(
            "SELECT name, rootpage FROM sqlite_schema WHERE type = 'index' AND sql IS NOT NULL AND (?1 IS NULL OR "
            "name = ?1) ORDER BY rootpage LIMIT 1", (index,)).fetchone()
    _zero_page(path, root)
    return name


def _cut_fts5_leaf(path: Path, table: str) -> None:
    """Damage one FTS5 inverted index: truncate its last leaf blob (its shadow b-tree stays sound)."""
    with closing(sqlite3.connect(str(path), isolation_level=None)) as conn:
        conn.execute(f"UPDATE {table}_data SET block = substr(block, 1, length(block) / 2) "
                     f"WHERE id = (SELECT max(id) FROM {table}_data)")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


# ------------------------------------------------------------------ the legacy store migrate-store reads


@pytest.fixture(scope="module")
def legacy_template(tmp_path_factory) -> Path:
    """The legacy fixture store (WAL, as the legacy provider writes it), checkpointed into one file, with rows in both
    FTS5 tables."""
    home = tmp_path_factory.mktemp("floor-legacy") / "home"
    legacy_fixture.build(home)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        for table in ("messages_fts", "messages_fts_trigram"):
            assert conn.execute(f"SELECT count(*) FROM {table}_data WHERE id > 10").fetchone()[0] > 0, table
    return home / "state.db"


@pytest.fixture
def legacy(legacy_template: Path, tmp_path: Path) -> Path:
    path = tmp_path / "home" / "state.db"
    path.parent.mkdir()
    shutil.copyfile(legacy_template, path)
    return path


def _quick_faults(legacy: Path) -> list[str]:
    """The quick_check faults of migrate-store's C0 check (the fixture's legacy shapes carry other C0 faults)."""
    return [fault for fault in _checks.c0_legacy(legacy)[2] if fault.startswith("quick_check:")]


def _take(live: Path) -> dict:
    return _backup.take(live, live.parent / "backup", identity(live))


def test_a_sound_legacy_store_with_fts5_passes_backup_and_preflight_checks_without_being_written(legacy: Path):
    raw = _raw_quick_check(legacy)
    if WRITES:
        assert raw and all(_REFUSED_WRITE in row and "FTS5 table main.messages_fts" in row for row in raw), raw
    else:
        assert raw == ["ok"]
    before = _hashes(legacy)
    assert _backup.quick_check(legacy) == "ok"
    assert _quick_faults(legacy) == []
    manifest = _take(legacy)
    assert manifest["quick_check"] == "ok"
    assert _hashes(legacy) == before
    backup_dir = legacy.parent / "backup"
    taken = _hashes(backup_dir / "state.db")
    assert _backup.verify(backup_dir)["sha256"] == manifest["sha256"]
    assert _hashes(backup_dir / "state.db") == taken and _hashes(legacy) == before


def test_a_damaged_btree_page_in_the_legacy_store_is_refused_on_every_version(legacy: Path):
    _zero_index_root(legacy, "idx_messages_session")
    before = _hashes(legacy)
    check = _backup.quick_check(legacy)
    assert check != "ok" and "Tree " in check and _REFUSED_WRITE not in check, check
    faults = _quick_faults(legacy)
    assert len(faults) == 1 and "Tree " in faults[0], faults
    with pytest.raises(MigrationFailed, match="failed quick_check"):
        _take(legacy)
    assert _hashes(legacy) == before


def test_a_damaged_legacy_fts5_index_is_refused_wherever_sqlite_can_check_it_read_only(legacy: Path):
    _cut_fts5_leaf(legacy, "messages_fts_trigram")
    before = _hashes(legacy)
    check = _backup.quick_check(legacy)
    faults = _quick_faults(legacy)
    if WRITES:
        # the gap: this SQLite cannot check an FTS5 index on a read-only connection; every b-tree still passes
        assert check == "ok" and faults == []
        assert any(_REFUSED_WRITE in row for row in _raw_quick_check(legacy))
    else:
        assert check != "ok" and "messages_fts_trigram" in check, check
        assert len(faults) == 1 and "messages_fts_trigram" in faults[0], faults
        with pytest.raises(MigrationFailed, match="failed quick_check"):
            _take(legacy)
    assert _hashes(legacy) == before


# ------------------------------------------------------------------ the sqlite-v2 store the admin doors check


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A quiet sqlite-v2 store whose projections.db holds rows in both FTS5 search tables."""
    home = tmp_path / "home"
    home.mkdir()
    StoreHolder(home / "state.db").close()
    with closing(sqlite3.connect(str(home / "projections.db"), isolation_level=None)) as conn:
        for rowid in range(1, 41):
            text = f"floor check message {rowid} about sqlite versions and inverted indexes"
            conn.execute("INSERT INTO search_msg(rowid, content, tool_name, tool_calls) VALUES (?, ?, 'tool', '')",
                         (rowid, text))
            conn.execute("INSERT INTO search_trigram(rowid, content, tool_name) VALUES (?, ?, 'tool')", (rowid, text))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        for table in ("search_msg", "search_trigram"):
            assert conn.execute(f"SELECT count(*) FROM {table}_data WHERE id > 10").fetchone()[0] > 0, table
    for name in ("state.db", "payloads.db"):
        with closing(sqlite3.connect(str(home / name), isolation_level=None)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return home / "state.db"


def _files(db: Path) -> list[Path]:
    return [db.with_name(name) for name in ("state.db", "payloads.db", "projections.db")]


def test_a_sound_v2_store_with_fts5_rows_passes_every_admin_check_without_being_written(store: Path):
    projections = store.with_name("projections.db")
    raw = _raw_quick_check(projections)
    assert (raw != ["ok"]) is WRITES and all(_REFUSED_WRITE in row for row in raw if row != "ok"), raw
    before = _hashes(*_files(store))
    admin = V2StoreAdmin(store)
    assert admin.integrity_check() == "ok"
    assert admin.has_structural_damage() is False
    assert admin._damaged_files() == []
    for path in _files(store):
        assert V2StoreAdmin.verify_file(path)["valid"] is True, path
    assert _hashes(*_files(store)) == before
    snapshot = Path(V2StoreAdmin(projections).preflight_backup()["path"])
    assert _raw_quick_check(snapshot) == raw
    assert _hashes(*_files(store)) == before


@pytest.mark.parametrize("name", ["state.db", "projections.db"])
def test_a_damaged_btree_page_in_a_v2_file_is_refused_on_every_version(store: Path, name: str):
    path = store.with_name(name)
    _zero_index_root(path)
    before = _hashes(*_files(store))
    admin = V2StoreAdmin(store)
    answer = admin.integrity_check()
    assert answer.startswith(f"{name}: " if name != "state.db" else "") and "Tree " in answer, answer
    assert _REFUSED_WRITE not in answer
    assert admin.has_structural_damage() is (name == "state.db")
    assert name in admin._damaged_files()
    verdict = V2StoreAdmin.verify_file(path)
    assert verdict["valid"] is False and _REFUSED_WRITE not in verdict["message"], verdict
    assert _hashes(*_files(store)) == before


@pytest.mark.parametrize("table", ["search_msg", "search_trigram"])
def test_a_damaged_v2_fts5_index_is_refused_wherever_sqlite_can_check_it_read_only(store: Path, table: str):
    projections = store.with_name("projections.db")
    _cut_fts5_leaf(projections, table)
    before = _hashes(*_files(store))
    admin = V2StoreAdmin(store)
    answer = admin.integrity_check()
    damaged = admin._damaged_files()
    verdict = V2StoreAdmin.verify_file(projections)
    if WRITES:
        # the gap: this SQLite cannot check an FTS5 index on a read-only connection; every b-tree still passes
        assert answer == "ok" and damaged == [] and verdict["valid"] is True, (answer, damaged, verdict)
    else:
        assert answer.startswith("projections.db: ") and answer.endswith(" (rebuildable)"), answer
        assert damaged == ["projections.db"]
        assert verdict["valid"] is False and table in verdict["message"], verdict
    assert admin.has_structural_damage() is False
    assert _hashes(*_files(store)) == before
