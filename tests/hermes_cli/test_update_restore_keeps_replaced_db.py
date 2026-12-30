"""The post-update guard must never destroy the only copy of rows newer than its snapshot."""

import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing, suppress
from pathlib import Path

import pytest

from hermes_cli import update_cmd_maint
from hermes_cli.backup import _should_exclude
from hermes_cli.backup_restore import _before_store_publish

_SNAPSHOT_ID = "20260101-pre-update"


def _make_db(path: Path, rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY, name TEXT)")
        conn.executemany("INSERT INTO sessions (name) VALUES (?)", [(f"row{i}",) for i in range(rows)])
    conn.close()


def _damage_sessions_btree(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name='sessions'").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    conn.close()
    with path.open("r+b") as stream:
        stream.seek((page - 1) * page_size)
        stream.write(b"\x00")


def _damaged_home_with_old_snapshot(tmp_path: Path) -> tuple[Path, bytes]:
    home = tmp_path / "home"
    state = home / "state.db"
    _make_db(state, 50)
    _damage_sessions_btree(state)
    _make_db(home / "state-snapshots" / _SNAPSHOT_ID / "state.db", 5)
    return home, state.read_bytes()


def _row_count(path: Path) -> int:
    with sqlite3.connect(path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    conn.close()
    return count


def test_auto_restore_keeps_the_replaced_db_and_names_it(tmp_path, capsys):
    home, damaged = _damaged_home_with_old_snapshot(tmp_path)
    (home / "state.db-wal").write_bytes(b"frames only this file holds")

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    assert _row_count(home / "state.db") == 5
    kept = min(home.glob("state.db.replaced-*"), key=lambda path: len(path.name))
    assert kept.read_bytes() == damaged
    assert kept.with_name(kept.name + "-wal").read_bytes() == b"frames only this file holds"
    assert kept.stat().st_mode & 0o077 == 0
    out = capsys.readouterr().out
    assert str(kept) in out
    assert "hermes sessions recover" in out


def test_refused_restore_leaves_no_copy_behind(tmp_path, monkeypatch, capsys):
    home, damaged = _damaged_home_with_old_snapshot(tmp_path)
    monkeypatch.setattr("hermes_cli.backup_restore._safe_restore_db", lambda src, dst: False)

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    assert (home / "state.db").read_bytes() == damaged
    assert not list(home.glob("state.db.replaced-*"))
    assert "state.db was not restored" in capsys.readouterr().out


def test_restore_failing_after_unlink_keeps_the_only_copy(tmp_path, monkeypatch, capsys):
    home, damaged = _damaged_home_with_old_snapshot(tmp_path)

    def unlink_then_fail(src, dst):
        _before_store_publish.get()()  # the restore copies aside before it touches dst
        dst.unlink()
        return False

    monkeypatch.setattr("hermes_cli.backup_restore._safe_restore_db", unlink_then_fail)

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    assert not (home / "state.db").exists()
    kept = min(home.glob("state.db.replaced-*"), key=lambda path: len(path.name))
    assert kept.read_bytes() == damaged
    assert str(kept) in capsys.readouterr().out


def test_no_restore_when_the_copy_cannot_be_written(tmp_path, monkeypatch, capsys):
    home, damaged = _damaged_home_with_old_snapshot(tmp_path)

    monkeypatch.setattr(update_cmd_maint, "_COPY_ASIDE_CHILD", "raise OSError(28, 'No space left on device')")

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    assert (home / "state.db").read_bytes() == damaged
    assert not list(home.glob("state.db.replaced-*"))
    assert "No space left on device" in capsys.readouterr().out


_WRITER = """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1], timeout=30)
conn.execute("CREATE TABLE late AS SELECT 'last committed row' AS name")
conn.commit()
print("committed", flush=True)
"""


def test_commit_from_another_process_during_the_restore_is_never_lost(tmp_path, monkeypatch):
    """A writer in another process (a CLI session, a cron run) committing while the guard copies
    state.db aside and restores it must find its row in the restored db or in the kept copy."""
    home, _ = _damaged_home_with_old_snapshot(tmp_path)
    keep, writers = update_cmd_maint._keep_replaced_state_db, []

    def copy_then_writer_commits(*args, **kwargs):
        kept = keep(*args, **kwargs)
        writer = subprocess.Popen([sys.executable, "-c", _WRITER, str(home / "state.db")],
                                  stdout=subprocess.PIPE, text=True)
        writers.append(writer)
        with suppress(subprocess.TimeoutExpired):
            writer.wait(timeout=2)  # a writer that is not held off commits well within this
        return kept

    monkeypatch.setattr(update_cmd_maint, "_keep_replaced_state_db", copy_then_writer_commits)

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    acknowledged = writers[0].communicate(timeout=60)[0]
    surviving = set()
    for db in [home / "state.db", *home.glob("state.db.replaced-*[0-9]")]:
        with closing(sqlite3.connect(db)) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='late'").fetchone():
                surviving.update(row[0] for row in conn.execute("SELECT name FROM late"))
    assert "committed" in acknowledged
    assert "last committed row" in surviving


def _wal_db_held_open(path: Path, rows: int) -> sqlite3.Connection:
    """A WAL-mode db whose session rows are still only in its -wal while the connection is open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY, name TEXT)")
    conn.executemany("INSERT INTO sessions (name) VALUES (?)", [(f"row{i}",) for i in range(rows)])
    conn.commit()
    return conn


def _symlinked_home(tmp_path: Path, build: Path) -> tuple[Path, Path]:
    """``home/state.db`` is a symlink to ``real/state.db``, a crash image of *build* (main + -wal)."""
    home, real = tmp_path / "home", tmp_path / "real"
    home.mkdir()
    real.mkdir()
    for suffix in ("", "-wal"):
        shutil.copyfile(f"{build}{suffix}", real / f"state.db{suffix}")
    (home / "state.db").symlink_to(real / "state.db")
    _make_db(home / "state-snapshots" / _SNAPSHOT_ID / "state.db", 5)
    return home, real


@pytest.mark.platforms("posix")
def test_symlinked_db_served_by_its_targets_wal_is_left_alone(tmp_path):
    """SQLite reads a symlinked db's -wal beside the link's target: a damaged main header with
    every page in that WAL is a readable db, never one to overwrite with an older snapshot."""
    build = tmp_path / "build" / "state.db"
    held = _wal_db_held_open(build, 50)
    home, real = _symlinked_home(tmp_path, build)
    held.close()
    with (real / "state.db").open("r+b") as stream:
        stream.write(b"\x00" * 16)

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    assert _row_count(home / "state.db") == 50


@pytest.fixture
def damaged_wal_db(tmp_path):
    build = tmp_path / "build" / "state.db"
    held = _wal_db_held_open(build, 0)
    held.execute("CREATE TABLE junk (x)")
    held.executemany("INSERT INTO junk VALUES (?)", [("x" * 500,) for _ in range(30)])
    held.commit()
    held.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    junk_root = held.execute("SELECT rootpage FROM sqlite_master WHERE name='junk'").fetchone()[0]
    page_size = held.execute("PRAGMA page_size").fetchone()[0]
    held.executemany("INSERT INTO sessions (name) VALUES (?)", [(f"row{i}",) for i in range(50)])
    held.commit()
    home = tmp_path / "home"
    _make_db(home / "state-snapshots" / _SNAPSHOT_ID / "state.db", 5)
    with closing(held):
        for suffix in ("", "-wal"):
            shutil.copyfile(f"{build}{suffix}", home / f"state.db{suffix}")
    with (home / "state.db").open("r+b") as stream:  # damage a table outside the WAL
        stream.seek((junk_root - 1) * page_size)
        stream.write(b"\x0d\xff\xff\xff")
    return home


def _check_wal_restore(home):
    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    assert _row_count(home / "state.db") == 5
    kept = min(home.glob("state.db.replaced-*"), key=lambda path: len(path.name))
    assert not kept.with_name(kept.name + "-shm").exists()
    with closing(sqlite3.connect(kept)) as conn:
        assert list(conn.execute("SELECT name FROM sessions ORDER BY id")) == [(f"row{i}",) for i in range(50)]


@pytest.mark.platforms("windows")
def test_windows_wal_restore_keeps_commits_under_the_write_lock(damaged_wal_db):
    _check_wal_restore(damaged_wal_db)


@pytest.mark.platforms("posix")
def test_kept_copy_of_a_symlinked_db_holds_its_targets_wal(tmp_path, damaged_wal_db):
    real = tmp_path / "real"
    real.mkdir()
    for suffix in ("", "-wal"):
        (damaged_wal_db / f"state.db{suffix}").rename(real / f"state.db{suffix}")
    (damaged_wal_db / "state.db").symlink_to(real / "state.db")
    _check_wal_restore(damaged_wal_db)


def test_wal_dependent_snapshot_restored_over_another_page_size_keeps_its_rows(tmp_path):
    """backup() cannot change a WAL database's page size, so the restore replaces the file: the
    snapshot must be published with the rows its -wal holds, never as its main file alone."""
    home, _ = _damaged_home_with_old_snapshot(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
    snapshot = home / "state-snapshots" / _SNAPSHOT_ID / "state.db"
    for path in snapshot.parent.iterdir():
        path.unlink()
    build = tmp_path / "build" / "state.db"
    build.parent.mkdir()
    with closing(sqlite3.connect(build)) as held:
        held.execute("PRAGMA page_size=8192")
        held.execute("PRAGMA journal_mode=WAL")
        held.execute("PRAGMA wal_autocheckpoint=0")
        held.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY, name TEXT)")
        held.executemany("INSERT INTO sessions (name) VALUES (?)", [(f"row{i}",) for i in range(5)])
        held.commit()
        for suffix in ("", "-wal"):
            shutil.copyfile(f"{build}{suffix}", f"{snapshot}{suffix}")

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    assert _row_count(home / "state.db") == 5


def test_backups_skip_the_kept_copy():
    assert _should_exclude(Path("state.db.replaced-20260101-000000-1"))
    assert _should_exclude(Path("profiles/work/state.db.replaced-20260101-000000-1-wal"))


def test_restore_published_but_damaged_says_the_db_was_replaced(tmp_path, monkeypatch, capsys):
    """#139012: once the snapshot is published the output must say state.db WAS replaced and
    where the old one is, never only "did not complete" as if nothing changed."""
    home, damaged = _damaged_home_with_old_snapshot(tmp_path)

    def publish_bad_bytes(src, dst):
        _before_store_publish.get()()
        dst.write_bytes(b"\x00" * 4096)
        return True

    monkeypatch.setattr("hermes_cli.backup_restore._safe_restore_db", publish_bad_bytes)

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    kept = min(home.glob("state.db.replaced-*"), key=lambda path: len(path.name))
    assert kept.read_bytes() == damaged
    out = capsys.readouterr().out
    assert f"state.db WAS replaced from snapshot {_SNAPSHOT_ID}" in out and str(kept) in out


def test_no_raw_copy_under_a_live_connection_in_this_process(tmp_path, capsys):
    """Closing a raw copy's handles would cancel this process's POSIX locks on state.db, so a
    live in-process connection refuses the restore before any byte is copied aside."""
    from hermes_cli.sqlite_safe_read import connect_tracked

    home, damaged = _damaged_home_with_old_snapshot(tmp_path)
    held = connect_tracked(home / "state.db", connect_fn=sqlite3.connect)
    try:
        update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)
    finally:
        held.close()

    assert (home / "state.db").read_bytes() == damaged
    assert not list(home.glob("state.db.replaced-*"))
    assert "state.db was not restored" in capsys.readouterr().out


def test_repair_landing_before_the_reservation_is_never_rolled_back(tmp_path, monkeypatch, capsys):
    """A repair that finishes between the guard's first check and its maintenance reservation
    must survive: the guard re-verifies under the reservation and leaves a readable db alone."""
    import gateway.runtime_ownership as ownership

    home, _ = _damaged_home_with_old_snapshot(tmp_path)
    repaired = tmp_path / "repaired.db"
    _make_db(repaired, 50)
    reserve = ownership.exclusive_maintenance

    def repair_then_reserve(homes, **kwargs):
        if repaired.exists():
            repaired.replace(home / "state.db")
        return reserve(homes, **kwargs)

    monkeypatch.setattr(ownership, "exclusive_maintenance", repair_then_reserve)

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    assert _row_count(home / "state.db") == 50
    assert "left unchanged" in capsys.readouterr().out


def test_empty_main_beside_a_stale_wal_is_restored(tmp_path):
    """A zero-byte main file beside a WAL too short to hold a frame opens as an empty database;
    SQLite sees no page there, so the guard must still restore this update's snapshot."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "state.db").touch()
    (home / "state.db-wal").write_bytes(b"stale")
    _make_db(home / "state-snapshots" / _SNAPSHOT_ID / "state.db", 5)

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    assert _row_count(home / "state.db") == 5


_LOCK_HOLDER = """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1], isolation_level=None)
conn.execute("BEGIN EXCLUSIVE")
print("locked", flush=True)
sys.stdin.read()
conn.rollback()
"""


def test_restored_db_locked_by_another_process_is_not_called_damaged(tmp_path, monkeypatch, capsys):
    """A process that reopens state.db the moment it is back can hold it locked while the guard
    checks the result: unreadable right now is deferred (#147938), never "missing tables"."""
    from hermes_cli import backup_restore

    home, _ = _damaged_home_with_old_snapshot(tmp_path)
    real_restore, holders = backup_restore._safe_restore_db, []

    def restore_then_lock(src, dst):
        ok = real_restore(src, dst)
        holder = subprocess.Popen([sys.executable, "-c", _LOCK_HOLDER, str(dst)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        holders.append(holder)
        assert holder.stdout.readline().strip() == "locked"
        return ok

    monkeypatch.setattr(backup_restore, "_safe_restore_db", restore_then_lock)
    try:
        update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)
    finally:
        for holder in holders:
            holder.communicate(input="", timeout=30)

    out = capsys.readouterr().out
    assert "WAS replaced" not in out and "Auto-restored" in out, out
    assert _row_count(home / "state.db") == 5


def _damage_v2_sessions_btree(path: Path) -> None:
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name='sessions'").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    with path.open("r+b") as stream:
        stream.seek((page - 1) * page_size)
        stream.write(b"\xff" * 8)


def test_sqlite_v2_auto_restore_advice_does_not_recommend_allow_partial(tmp_path, monkeypatch, capsys):
    """Damaged sqlite-v2 stores are refused even with --allow-partial; auto-restore advice
    must point sqlite-v2 profiles to restoring a backup rather than partial salvage."""
    import persistence_assembly
    from hermes_cli import backup
    from tests.fixtures.storage_seed import seed_session

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("persistence:\n  provider: sqlite-v2\n", encoding="utf-8")
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as store:
        seed_session(store, "chat", "cli")
    persistence_assembly.close_all_stores()

    snap_id = backup.create_quick_snapshot(hermes_home=home)
    _damage_v2_sessions_btree(home / "state.db")

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=snap_id)

    out = capsys.readouterr().out
    assert "Auto-restored from snapshot" in out, out
    assert "--allow-partial" not in out
    assert "backup" in out.lower()


def test_auto_restore_keeps_payloads_db_beside_replaced_sqlite_v2_db(tmp_path, monkeypatch):
    """When auto-restore replaces a damaged sqlite-v2 store, the kept backup must also include
    payloads.db so messages over 64 KB written after the snapshot are not lost."""
    import persistence_assembly
    from hermes_cli import backup
    from persistence import SessionId
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_seed import seed_session

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("persistence:\n  provider: sqlite-v2\n", encoding="utf-8")
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as store:
        seed_session(store, "chat", "cli")
    persistence_assembly.close_all_stores()

    snap_id = backup.create_quick_snapshot(hermes_home=home)

    big = "L" * 100_000
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as store:
        store.messages.append(SessionId("chat"), NewMessage(role="user", content=big))
    persistence_assembly.close_all_stores()
    with closing(sqlite3.connect(home / "payloads.db", isolation_level=None)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    expected_payloads = (home / "payloads.db").read_bytes()

    _damage_v2_sessions_btree(home / "state.db")

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=snap_id)

    kept = min(home.glob("state.db.replaced-*"), key=lambda path: len(path.name))
    kept_payloads = kept.with_name(f"{kept.name}.payloads.db")
    assert kept_payloads.exists()
    assert kept_payloads.read_bytes() == expected_payloads
    assert _should_exclude(Path(kept_payloads.name))


def test_keep_and_discard_replaced_state_db_handles_payloads_sidecars(tmp_path):
    """_keep_replaced_state_db copies payloads.db and its non-shm sidecars, and
    _discard_kept_state_db removes all of them."""
    state = tmp_path / "state.db"
    state.write_bytes(b"state")
    payloads = tmp_path / "payloads.db"
    payloads.write_bytes(b"payloads")
    (tmp_path / "payloads.db-wal").write_bytes(b"payloads-wal")
    (tmp_path / "payloads.db-journal").write_bytes(b"payloads-journal")
    (tmp_path / "payloads.db-shm").write_bytes(b"payloads-shm")
    kept = tmp_path / "state.db.replaced-20260101-000000-1"

    update_cmd_maint._keep_replaced_state_db(state, kept)

    kept_payloads = kept.with_name(f"{kept.name}.payloads.db")
    assert kept_payloads.read_bytes() == b"payloads"
    assert kept_payloads.with_name(kept_payloads.name + "-wal").read_bytes() == b"payloads-wal"
    assert kept_payloads.with_name(kept_payloads.name + "-journal").read_bytes() == b"payloads-journal"
    assert not kept_payloads.with_name(kept_payloads.name + "-shm").exists()

    update_cmd_maint._discard_kept_state_db(kept)

    assert not list(tmp_path.glob("state.db.replaced-*"))
