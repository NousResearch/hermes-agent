"""The kill matrix's own integrity check of a case's state.db (``kill_wrapper.invariant``), proven on damaged copies.

The check is independent of the code under test: ``PRAGMA quick_check`` on a read-write connection to a scratch copy
the helper makes itself, never on the case's file (SQLite 3.44.6 answers every FTS5 table of a sound file as
unverifiable on a read-only connection, spec 036 P1 floor). These tests run on whatever SQLite the interpreter loads:
a sound legacy or sqlite-v2 store passes and the check changes no file of the case's home; a damaged b-tree page or FTS5
index in a copy of either fails the case; and the verdict does not come from the product's own integrity helpers.
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw


@pytest.fixture(scope="module")
def templates(tmp_path_factory) -> dict[str, Path]:
    """A quiet legacy fixture home and a switched sqlite-v2 home made from it, built once."""
    root = tmp_path_factory.mktemp("kill-check")
    legacy = kw.build_template(root / "legacy" / "home")
    switched = root / "switched" / "home"
    shutil.copytree(legacy, switched)
    kw.make_switched(switched)
    return {"legacy": legacy, "v2": switched}


@pytest.fixture(params=["legacy", "v2"])
def home(request, templates, tmp_path) -> Path:
    home = kw.copy_home(templates[request.param], tmp_path / "home")
    assert kw.store_kind(home / "state.db") == request.param
    return home


def _files(home: Path) -> dict[str, str]:
    return {str(p.relative_to(home)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(home.rglob("*")) if p.is_file()}


def _checkpoint(path: Path) -> None:
    with closing(sqlite3.connect(str(path), isolation_level=None)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _zero_index_root(path: Path) -> None:
    """Damage one b-tree: zero the root page of the file's first declared index."""
    _checkpoint(path)
    with closing(sqlite3.connect(str(path), isolation_level=None)) as conn:
        size = conn.execute("PRAGMA page_size").fetchone()[0]
        (root,) = conn.execute("SELECT rootpage FROM sqlite_schema WHERE type = 'index' AND sql IS NOT NULL "
                               "ORDER BY rootpage LIMIT 1").fetchone()
    with open(path, "r+b") as handle:
        handle.seek((root - 1) * size)
        handle.write(b"\x00" * size)


def _cut_fts5_leaf(path: Path, table: str) -> None:
    """Damage one FTS5 inverted index: truncate its last leaf blob (its shadow b-tree stays sound)."""
    with closing(sqlite3.connect(str(path), isolation_level=None)) as conn:
        conn.execute(f"UPDATE {table}_data SET block = substr(block, 1, length(block) / 2) "
                     f"WHERE id = (SELECT max(id) FROM {table}_data)")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _quick_check_violations(home: Path) -> list[str]:
    return [v for v in kw.invariant(home) if "fails quick_check" in v]


def test_a_sound_store_passes_and_the_check_changes_no_file_of_the_case_home(home: Path):
    before = _files(home)
    assert kw.quick_check(home / "state.db") == [("ok",)]
    assert _files(home) == before
    assert kw.invariant(home) == []


def test_a_damaged_btree_page_in_a_copy_of_the_store_fails_the_case(home: Path):
    _zero_index_root(home / "state.db")
    before = _files(home)
    check = kw.quick_check(home / "state.db")
    assert _files(home) == before
    assert check != [("ok",)] and any("Tree " in str(row) for row in check), check
    assert len(_quick_check_violations(home)) == 1, kw.invariant(home)


@pytest.mark.parametrize("table", ["messages_fts", "messages_fts_trigram"])
def test_a_damaged_fts5_index_in_a_copy_of_the_legacy_store_fails_the_case(templates, tmp_path, table: str):
    """Caught on every version, 3.44.6 included: the check's connection can write, so FTS5 verifies its index."""
    home = kw.copy_home(templates["legacy"], tmp_path / "home")
    _cut_fts5_leaf(home / "state.db", table)
    before = _files(home)
    check = kw.quick_check(home / "state.db")
    assert _files(home) == before
    assert check != [("ok",)] and any(table in str(row) for row in check), check
    assert len(_quick_check_violations(home)) == 1, kw.invariant(home)


def test_damage_committed_only_to_the_wal_fails_the_case(templates, tmp_path):
    """A case killed before a checkpoint leaves its last commits in state.db-wal: the check copies the WAL too."""
    home = kw.copy_home(templates["legacy"], tmp_path / "home")
    state_db = home / "state.db"
    _checkpoint(state_db)
    assert kw.quick_check(state_db) == [("ok",)]
    with closing(sqlite3.connect(str(state_db), isolation_level=None)) as writer:
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("UPDATE messages_fts_trigram_data SET block = substr(block, 1, length(block) / 2) "
                       "WHERE id = (SELECT max(id) FROM messages_fts_trigram_data)")
        assert Path(f"{state_db}-wal").stat().st_size > 0
        before = _files(home)
        check = kw.quick_check(state_db)
        assert _files(home) == before
    assert check != [("ok",)] and any("messages_fts_trigram" in str(row) for row in check), check


def test_the_check_refuses_a_missing_state_db(tmp_path):
    with pytest.raises(FileNotFoundError):
        kw.quick_check(tmp_path / "state.db")


def test_the_check_runs_read_write_on_a_copy_outside_the_case_home(home: Path, monkeypatch):
    """Where the quick_check ran: never on the case's own file, never on a read-only connection."""
    opened: list[str] = []
    real = sqlite3.connect

    class Recording(sqlite3.Connection):
        target = ""

        def execute(self, sql, *args):
            if "quick_check" in sql.lower():
                opened.append(self.target)
            return super().execute(sql, *args)

    def connect(database, *args, **kwargs):
        conn = real(database, *args, factory=Recording, **kwargs)
        conn.target = str(database)
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect)
    assert kw.invariant(home) == []
    assert opened, "no quick_check ran"
    for target in opened:
        assert "mode=ro" not in target, target
        assert str(home) not in target and str(home.resolve()) not in target, target


def test_the_verdict_does_not_come_from_the_product_integrity_helpers(home: Path, monkeypatch):
    from persistence.sqlite_v2.admin import _integrity
    from persistence.sqlite_v2.migrate import _backup

    def refuse(*_a, **_k):
        raise AssertionError("the kill matrix's check must not call the code under test")

    monkeypatch.setattr(_integrity, "check", refuse)
    monkeypatch.setattr(_backup, "quick_check", refuse)
    assert kw.invariant(home) == []
    _zero_index_root(home / "state.db")
    assert len(_quick_check_violations(home)) == 1, kw.invariant(home)
