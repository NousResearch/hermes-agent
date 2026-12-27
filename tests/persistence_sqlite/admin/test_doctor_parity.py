"""``DoctorAdmin`` on real seeded, damaged and held files: the health probes, integrity check, repair guard and schema
repair. A held file is held by a child process with an open read transaction, started and stopped around the case."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from pathlib import Path

import pytest

from persistence import PermanentStoreError, PersistenceError, ProfileScope, StoreContention
from persistence.sqlite import SQLiteBackend
from persistence.sqlite.admin import SQLiteStoreAdmin, _doctor
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway.change_watcher import _newest_mtime_ns

_HOLD = """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1], isolation_level=None)
conn.execute("BEGIN")
conn.execute("SELECT COUNT(*) FROM sessions").fetchone()
print("ready", flush=True)
sys.stdin.read()
"""


def _seed(path: Path, *, rows: int = 120) -> Path:
    from hermes_state import SessionDB

    path.parent.mkdir(parents=True, exist_ok=True)
    db = SessionDB(db_path=path)
    try:
        db.create_session("s1", source="cli")
        for i in range(rows):
            db.append_message("s1", "user", f"hello {i} alpha beta " + "lorem " * 30)
    finally:
        db.close()
    with closing(sqlite3.connect(path)) as raw:
        raw.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return path


def _store_seed(path: Path, *, rows: int = 120) -> Path:
    """One session of ``rows`` user messages written through the backend's store, its WAL checkpointed into the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    scope = ProfileScope(profile_dir=path.parent, name="default")
    backend = SQLiteBackend({scope.hermes_home_key: path})
    try:
        store = backend.open(scope)
        seed_session(store, "s1", "cli")
        seed_messages(store, "s1", *({"role": "user", "content": f"hello {i} alpha beta " + "lorem " * 30}
                                     for i in range(rows)))
    finally:
        backend.close()
    with closing(sqlite3.connect(path)) as raw:
        raw.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return path


def _dump(path: Path) -> dict:
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
        return {t: sorted(conn.execute(f"SELECT * FROM {t}").fetchall(), key=repr) for t in ("sessions", "messages")}


@pytest.fixture
def store_path(tmp_path):
    return _store_seed(tmp_path / "home" / "state.db")


def _tear_sessions_btree(path: Path) -> None:
    """Zero the page-type byte of the ``sessions`` root page: canonical-table damage, not FTS.

    Overwriting the page-type byte fails ``btreeInitPage`` deterministically; writing an
    out-of-page cell pointer (``0xFFFF``) makes SQLite 3.53's ``PRAGMA integrity_check``
    alternate between raising and returning different row texts on the same file."""
    with closing(sqlite3.connect(path)) as raw:
        page_size = raw.execute("PRAGMA page_size").fetchone()[0]
        root = raw.execute("SELECT rootpage FROM sqlite_master WHERE name='sessions'").fetchone()[0]
    with open(path, "r+b") as f:
        f.seek((root - 1) * page_size)
        f.write(b"\x00")


def _corrupt_fts_index_data(path: Path) -> None:
    """Garbage FTS5 shadow blocks: reads and integrity_check pass, the MATCH and write probes fail."""
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("UPDATE messages_fts_data SET block = X'DEADBEEFDEADBEEF'")


def _corrupt_duplicate_fts(path: Path) -> None:
    """A duplicate ``messages_fts`` row in sqlite_master: every statement fails with a malformed schema."""
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA writable_schema=ON")
        conn.execute(
            "INSERT INTO sqlite_master (type, name, tbl_name, rootpage, sql) "
            "SELECT type, name, tbl_name, rootpage, sql FROM sqlite_master WHERE name='messages_fts'")
        conn.commit()


@contextmanager
def _held(*paths: Path):
    """One child process per path holding it open inside a read transaction until the block exits."""
    procs = [subprocess.Popen([sys.executable, "-c", _HOLD, str(path)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) for path in paths]
    try:
        for proc in procs:
            assert proc.stdout.readline().strip() == "ready"
        yield procs
    finally:
        for proc in procs:
            proc.kill()
            proc.wait(timeout=10)


def _admin(path: Path, *, read_only: bool = True) -> SQLiteStoreAdmin:
    return SQLiteStoreAdmin(path, read_only=read_only)


# holders and stats


def test_probes_on_a_quiet_file(store_path):
    admin = _admin(store_path)
    assert admin.stats()["sessions"] == 1 and admin.stats()["messages"] == 120
    assert admin.deleted_sidecar_holders() == []
    assert admin.foreign_holders() == []
    assert admin.held_refusal(command="optimize-storage") is None
    assert admin.live_writer_holds() is False


def test_probes_on_a_held_file(store_path):
    admin = _admin(store_path)
    with _held(store_path) as (proc,):
        assert {pid for pid, _ in admin.foreign_holders()} == {proc.pid}
        assert admin.holder_count() >= 1
        for force_hint in ("--force", None):
            refusal = admin.held_refusal(command="optimize-storage", force_hint=force_hint)
            assert refusal is not None and str(proc.pid) in refusal
        assert admin.live_writer_holds() is True


@pytest.mark.platforms("linux")
def test_deleted_sidecar_holders(store_path):
    """A child keeps the WAL sidecars open while their paths are unlinked: a retired generation."""
    with _held(store_path) as (proc,):
        for suffix in ("-wal", "-shm"):
            Path(f"{store_path}{suffix}").unlink()
        assert {pid for pid, _ in _admin(store_path).deleted_sidecar_holders()} == {proc.pid}


def test_change_stamp(store_path, tmp_path):
    expected = _newest_mtime_ns((store_path, store_path.with_name(f"{store_path.name}-wal")))
    assert expected is not None and _admin(store_path).change_stamp() == expected
    assert _admin(tmp_path / "missing" / "state.db").change_stamp() is None


# health probes


@pytest.mark.parametrize("damage", [None, _corrupt_fts_index_data, _tear_sessions_btree])
def test_opens_cleanly_and_structural_damage(store_path, damage):
    if damage is not None:
        damage(store_path)
    assert (_admin(store_path).opens_cleanly() is None) is (damage is None)
    assert _admin(store_path).has_structural_damage() is (damage is _tear_sessions_btree)


@pytest.mark.parametrize("should_fix", [False, True])
def test_write_health_reason_on_a_quiet_file(store_path, should_fix):
    assert _admin(store_path).write_health_reason(should_fix=should_fix) is None
    _corrupt_fts_index_data(store_path)
    before = _dump(store_path)
    assert _admin(store_path).write_health_reason(should_fix=should_fix) is not None
    assert _dump(store_path) == before


def test_write_health_reason_on_a_held_file_probes_a_snapshot(store_path):
    _corrupt_fts_index_data(store_path)
    before = _dump(store_path)
    with _held(store_path):
        assert _admin(store_path).write_health_reason(should_fix=False) is not None
    assert _dump(store_path) == before


# exclusive repair guard


def _write_refused(path: Path) -> bool:
    with closing(sqlite3.connect(path, timeout=0.0, isolation_level=None)) as other:
        try:
            other.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            return True
        other.execute("ROLLBACK")
        return False


def test_exclusive_repair_guard_excludes_other_writers(store_path):
    with _admin(store_path).exclusive_repair_guard():
        assert _write_refused(store_path) is True
    assert _write_refused(store_path) is False


def test_exclusive_repair_guard_on_a_held_file_raises_contention(store_path):
    entered = False
    with _held(store_path), pytest.raises(StoreContention):
        with _admin(store_path).exclusive_repair_guard():
            entered = True
    assert not entered


# integrity check and journal mode


@pytest.mark.parametrize("damage", [None, _tear_sessions_btree])
def test_integrity_check(store_path, damage):
    if damage is not None:
        damage(store_path)
    assert (_admin(store_path).integrity_check(deadline_s=60.0) == "ok") is (damage is None)


def test_integrity_check_of_a_missing_file(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    assert _admin(home / "state.db").integrity_check() == "absent"
    assert list(home.iterdir()) == []


@pytest.mark.parametrize("mode", ["wal", "delete"])
def test_journal_mode(store_path, mode):
    with closing(sqlite3.connect(store_path, isolation_level=None)) as conn:
        conn.execute(f"PRAGMA journal_mode={mode}")
    assert _admin(store_path).journal_mode() == mode


# schema repair


@pytest.mark.parametrize("backup", [True, False])
def test_repair_schema_of_a_malformed_schema(store_path, backup):
    before = _dump(store_path)
    _corrupt_duplicate_fts(store_path)
    assert _admin(store_path).opens_cleanly() is not None
    report = _admin(store_path, read_only=False).repair_schema(backup=backup)
    assert report["repaired"] is True
    assert Path(report["backup_path"]).is_file() if backup else report["backup_path"] is None
    assert _dump(store_path) == before
    assert _admin(store_path).opens_cleanly() is None


def test_repair_schema_of_a_missing_file(tmp_path):
    missing = tmp_path / "missing" / "state.db"
    report = _admin(missing, read_only=False).repair_schema()
    assert report["repaired"] is False and report["error"] == f"{missing} does not exist"


def test_repair_schema_on_a_read_only_handle_refuses(store_path):
    _corrupt_duplicate_fts(store_path)
    with pytest.raises(PermanentStoreError):
        _admin(store_path).repair_schema()
    assert _admin(store_path).opens_cleanly() is not None


def test_integrity_check_claims_and_renews_the_startup_lease(store_path, monkeypatch):
    import hermes_startup_watchdog
    from persistence.sqlite._state import repair

    calls: list[tuple[float, str]] = []
    monkeypatch.setattr(
        hermes_startup_watchdog, "report_startup_progress",
        lambda seconds, *, phase: calls.append((seconds, phase)),
    )
    monkeypatch.setattr(repair, "_INTEGRITY_CHECK_LEASE_RENEW_S", 0.0)
    monkeypatch.setattr(repair, "_INTEGRITY_CHECK_PROGRESS_OPS", 1_000)
    assert _admin(store_path).integrity_check() == "ok"
    assert len(calls) > 1 and {phase for _, phase in calls} == {"state_db_unclean_integrity_check"}


def test_the_repair_guard_checkpoints_the_wal(store_path):
    with closing(sqlite3.connect(store_path, isolation_level=None)) as conn:
        conn.execute("PRAGMA journal_mode=wal")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        # The frames written below stay in the WAL after this connection closes.
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute("CREATE TABLE IF NOT EXISTS filler (x BLOB)")
        conn.executemany("INSERT INTO filler VALUES (?)", [(b"x" * 4000,) for _ in range(50)])
    size = store_path.stat().st_size
    with _admin(store_path).exclusive_repair_guard() as guard:
        guard.wal_checkpoint_passive()
        assert store_path.stat().st_size > size


@pytest.mark.parametrize("should_fix, answer", [(False, _doctor.WRITE_PROBE_SKIPPED), (True, None)])
def test_write_health_reason_skips_a_held_file_over_the_snapshot_limit(store_path, monkeypatch, should_fix, answer):
    monkeypatch.setattr(_doctor, "_WRITE_PROBE_SNAPSHOT_MAX_BYTES", 0)
    with _held(store_path):
        assert _admin(store_path).write_health_reason(should_fix=should_fix) == answer


def test_session_row_count(store_path):
    assert _admin(store_path).session_row_count() == 1


def test_session_row_count_of_a_file_that_is_no_database_raises_the_store_error(tmp_path):
    path = tmp_path / "state.db"
    path.write_bytes(b"not a database" * 512)
    with pytest.raises(PersistenceError, match="file is not a database"):
        _admin(path).session_row_count()
