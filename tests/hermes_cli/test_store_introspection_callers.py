"""What the bundle-migration downgrade check, the post-restore table check and the uninstall home guard answer for
each state.db they can meet: readable, missing, locked, unreadable, or not Hermes's at all."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from hermes_cli import data_cleanup, update_cmd_maint
from hermes_cli.bundle_migration import git_safety
from hermes_cli.bundle_migration.git_safety import assess_downgrade_risk

# What assess_downgrade_risk's loop catches from the per-profile read: any of these is "schema unavailable".
_UNAVAILABLE = (sqlite3.Error, OSError, ValueError)


def _db(path: Path, *statements: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        for statement in statements:
            conn.execute(statement)
        conn.commit()
    return path


def _versioned(path: Path, value: str = "7") -> Path:
    return _db(path, "CREATE TABLE schema_version (version INTEGER)", f"INSERT INTO schema_version VALUES ({value})")


def _hermes_like(path: Path, *extra: str) -> Path:
    return _db(path, "CREATE TABLE schema_version (version INTEGER)", "INSERT INTO schema_version VALUES (7)",
               "CREATE TABLE sessions (id TEXT)", "CREATE TABLE messages (id INTEGER)",
               *(f"CREATE TABLE {name} (x)" for name in extra))


def _garbage(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not a database" * 512)
    return path


@pytest.fixture
def lock_exclusively():
    """Hold an EXCLUSIVE lock on a rollback-journal database, the way a writer mid-commit does."""
    held: list[sqlite3.Connection] = []

    def hold(path: Path) -> Path:
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("PRAGMA journal_mode=DELETE")
        conn = sqlite3.connect(path, isolation_level=None)
        conn.execute("BEGIN EXCLUSIVE")
        held.append(conn)
        return path

    yield hold
    for conn in held:
        conn.rollback()
        conn.close()


def _schema_reasons(home: Path) -> tuple[int | None, tuple[str, ...]]:
    risk = assess_downgrade_risk(None, home, source_git=None)
    return risk.source_schema_version, risk.reasons


# --- git_safety: the downgrade check's per-profile schema version (#169968) ---


def test_schema_version_is_read_from_the_store(tmp_path):
    db = _versioned(tmp_path / "state.db", "7")
    assert git_safety._read_state_db_schema_version(db) == 7


def test_a_missing_store_has_no_schema_version(tmp_path):
    assert git_safety._read_state_db_schema_version(tmp_path / "state.db") is None
    assert _schema_reasons(tmp_path) == (None, ())


@pytest.mark.parametrize("value", ["NULL", "'seven'", "7.5"])
def test_an_invalid_recorded_version_raises_value_error(tmp_path, value):
    db = _versioned(tmp_path / "state.db", value)
    with pytest.raises(ValueError, match="Missing or invalid schema version"):
        git_safety._read_state_db_schema_version(db)


def test_an_empty_version_table_raises_value_error(tmp_path):
    db = _db(tmp_path / "state.db", "CREATE TABLE schema_version (version INTEGER)")
    with pytest.raises(ValueError, match="Missing or invalid schema version"):
        git_safety._read_state_db_schema_version(db)


@pytest.mark.parametrize("make", [
    pytest.param(lambda p: _db(p, "CREATE TABLE kv (k)"), id="no-version-table"),
    pytest.param(_garbage, id="not-a-database"),
    pytest.param(lambda p: p.mkdir(parents=True), id="a-directory"),
    pytest.param(lambda p: p.symlink_to(p.parent / "gone.db"), id="dangling-symlink"),
])
def test_an_unreadable_store_raises_and_reads_as_schema_unavailable(tmp_path, make):
    make(tmp_path / "state.db")
    with pytest.raises(_UNAVAILABLE):
        git_safety._read_state_db_schema_version(tmp_path / "state.db")
    assert _schema_reasons(tmp_path) == (None, ("state_db_schema_unavailable",))


def test_a_locked_store_raises_and_reads_as_schema_unavailable(tmp_path, lock_exclusively):
    db = lock_exclusively(_versioned(tmp_path / "state.db"))
    with pytest.raises(_UNAVAILABLE):
        git_safety._read_state_db_schema_version(db)
    assert _schema_reasons(tmp_path) == (None, ("state_db_schema_unavailable",))


def test_a_newer_profile_store_is_found_beside_an_unreadable_one(tmp_path):
    _versioned(tmp_path / "state.db", "999")
    _garbage(tmp_path / "profiles" / "work" / "state.db")
    version, reasons = _schema_reasons(tmp_path)
    assert version == 999
    assert "state_db_schema_unavailable" in reasons and "state_db_schema_newer" in reasons


# --- update_cmd_maint: the tables a restore lost ---


def test_the_tables_a_restore_lost_are_listed_sorted(tmp_path):
    snap = _hermes_like(tmp_path / "snap" / "state.db", "zeta", "alpha")
    restored = _hermes_like(tmp_path / "home" / "state.db")
    assert update_cmd_maint._tables_missing_after_restore(restored, snap) == ["alpha", "zeta"]


def test_a_complete_restore_lists_nothing(tmp_path):
    snap = _hermes_like(tmp_path / "snap" / "state.db")
    restored = _hermes_like(tmp_path / "home" / "state.db", "extra")
    assert update_cmd_maint._tables_missing_after_restore(restored, snap) == []


@pytest.mark.parametrize("broken", ["restored", "snapshot"])
@pytest.mark.parametrize("make", [
    pytest.param(_garbage, id="not-a-database"),
    pytest.param(lambda p: p.parent.mkdir(parents=True, exist_ok=True), id="missing"),
])
def test_an_unreadable_side_answers_none(tmp_path, broken, make):
    snap, restored = tmp_path / "snap" / "state.db", tmp_path / "home" / "state.db"
    _hermes_like(restored if broken == "snapshot" else snap)
    make(snap if broken == "snapshot" else restored)
    assert update_cmd_maint._tables_missing_after_restore(restored, snap) is None


def test_a_locked_restored_store_answers_none(tmp_path, lock_exclusively):
    snap = _hermes_like(tmp_path / "snap" / "state.db", "extra")
    restored = lock_exclusively(_hermes_like(tmp_path / "home" / "state.db"))
    assert update_cmd_maint._tables_missing_after_restore(restored, snap) is None


# --- data_cleanup: is this state.db Hermes's own? ---


def test_a_store_with_hermes_tables_is_hermes(tmp_path):
    assert data_cleanup._is_hermes_state_db(_hermes_like(tmp_path / "state.db", "kv")) is True


@pytest.mark.parametrize("make", [
    pytest.param(lambda p: _db(p, "CREATE TABLE kv (k)"), id="another-apps-database"),
    pytest.param(lambda p: _db(p, "CREATE TABLE sessions (id)", "CREATE TABLE messages (id)"), id="partial-tables"),
    pytest.param(_garbage, id="not-a-database"),
    pytest.param(lambda p: p.write_bytes(b""), id="empty-file"),
])
def test_a_store_without_hermes_tables_is_not_hermes(tmp_path, make):
    make(tmp_path / "state.db")
    assert data_cleanup._is_hermes_state_db(tmp_path / "state.db") is False


def test_a_locked_store_is_not_hermes(tmp_path, lock_exclusively):
    db = lock_exclusively(_hermes_like(tmp_path / "state.db"))
    assert data_cleanup._is_hermes_state_db(db) is False


def test_checking_another_apps_folder_adds_nothing_to_it(tmp_path, monkeypatch):
    app = tmp_path / "code" / "app"
    _db(app / "state.db", "CREATE TABLE kv (k)")
    (app / "config.yaml").write_text("name: app\n", encoding="utf-8")
    # Uninstall checks the folder HERMES_HOME names, so the folder under test is the current home.
    monkeypatch.setenv("HERMES_HOME", str(app))
    before = sorted(p.name for p in app.iterdir())
    assert data_cleanup._is_hermes_state_db(app / "state.db") is False
    # SQLite's own -wal/-shm sidecars aside, the folder holds what it held.
    after = sorted(p.name for p in app.iterdir() if not p.name.endswith(("-wal", "-shm")))
    assert after == before


# --- the current home's configuration plays no part in reading a file ---


@pytest.fixture
def current_home(tmp_path, monkeypatch):
    home = tmp_path / "current-home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def test_the_downgrade_and_restore_checks_leave_the_current_home_alone(tmp_path, current_home):
    inspected = tmp_path / "inspected"
    _versioned(inspected / "state.db", "7")
    snap = _hermes_like(tmp_path / "snap" / "state.db", "lost")
    restored = _hermes_like(tmp_path / "restored" / "state.db")
    assert _schema_reasons(inspected) == (7, ())
    assert update_cmd_maint._tables_missing_after_restore(restored, snap) == ["lost"]
    assert not current_home.exists()


def test_a_current_home_naming_another_store_provider_reads_the_same_answers(tmp_path, current_home):
    current_home.mkdir()
    (current_home / "config.yaml").write_text("persistence:\n  provider: not-installed\n", encoding="utf-8")
    inspected = tmp_path / "inspected"
    _versioned(inspected / "state.db", "7")
    snap = _hermes_like(tmp_path / "snap" / "state.db", "lost")
    restored = _hermes_like(tmp_path / "restored" / "state.db")
    assert _schema_reasons(inspected) == (7, ())
    assert update_cmd_maint._tables_missing_after_restore(restored, snap) == ["lost"]
    assert data_cleanup._is_hermes_state_db(restored) is True


# --- a backend without the admin capability: each caller keeps its "cannot read" answer ---


@pytest.fixture
def no_physical_admin(monkeypatch):
    import persistence_assembly
    from persistence.core.admin import PHYSICAL_ADMIN, AdminUnsupported

    monkeypatch.setattr(persistence_assembly, "open_store_admin",
                        lambda *a, **k: AdminUnsupported(PHYSICAL_ADMIN, "in_memory"))


def test_without_admin_the_downgrade_check_reads_schema_unavailable(tmp_path, no_physical_admin):
    db = _versioned(tmp_path / "state.db", "999")
    with pytest.raises(ValueError, match="in_memory store has no physical_admin"):
        git_safety._read_state_db_schema_version(db)
    assert _schema_reasons(tmp_path) == (None, ("state_db_schema_unavailable",))


def test_without_admin_the_restore_check_and_home_guard_cannot_read(tmp_path, no_physical_admin):
    snap = _hermes_like(tmp_path / "snap" / "state.db", "extra")
    restored = _hermes_like(tmp_path / "home" / "state.db")
    assert update_cmd_maint._tables_missing_after_restore(restored, snap) is None
    assert data_cleanup._is_hermes_state_db(restored) is False


def test_a_symlink_loop_the_door_cannot_resolve_reads_as_unreadable(tmp_path, monkeypatch):
    """Python 3.11 and 3.12 raise RuntimeError resolving a symlink loop; each check keeps its unreadable answer."""
    import persistence_assembly

    def loop(*_a, **_k):
        raise RuntimeError("Symlink loop from 'state.db'")

    monkeypatch.setattr(persistence_assembly, "open_store_admin", loop)
    db = _versioned(tmp_path / "state.db", "999")
    with pytest.raises(OSError, match="Symlink loop"):
        git_safety._read_state_db_schema_version(db)
    assert _schema_reasons(tmp_path) == (None, ("state_db_schema_unavailable",))
    assert update_cmd_maint._tables_missing_after_restore(db, db) is None
    assert data_cleanup._is_hermes_state_db(db) is False


def test_each_check_waits_its_own_lock_timeout(tmp_path, monkeypatch):
    import persistence_assembly

    real = persistence_assembly.open_store_admin
    waits: list[tuple[str, float]] = []

    class Recording:
        def __init__(self, admin):
            self._admin = admin

        def schema_version_of(self, path, *, timeout_s):
            waits.append(("schema_version_of", timeout_s))
            return self._admin.schema_version_of(path, timeout_s=timeout_s)

        def table_names_of(self, path, *, timeout_s):
            waits.append(("table_names_of", timeout_s))
            return self._admin.table_names_of(path, timeout_s=timeout_s)

    monkeypatch.setattr(persistence_assembly, "open_store_admin", lambda *a, **k: Recording(real(*a, **k)))
    db = _hermes_like(tmp_path / "state.db")

    git_safety._read_state_db_schema_version(db)
    assert waits == [("schema_version_of", 1)]
    waits.clear()
    data_cleanup._is_hermes_state_db(db)
    assert waits == [("table_names_of", 1)]
    waits.clear()
    update_cmd_maint._tables_missing_after_restore(db, db)
    assert waits == [("table_names_of", 5.0), ("table_names_of", 5.0)]
