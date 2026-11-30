"""The post-update guard must never destroy the only copy of rows newer than its snapshot."""

import sqlite3
from contextlib import closing
from pathlib import Path

from gateway.runtime_ownership import OwnershipConflict, ProfileOwnership
from hermes_cli import update_cmd_maint
from hermes_cli.backup import _should_exclude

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

    def no_space(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(update_cmd_maint.shutil, "copy2", no_space)

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    assert (home / "state.db").read_bytes() == damaged
    assert not list(home.glob("state.db.replaced-*"))
    assert "No space left on device" in capsys.readouterr().out


def test_row_committed_after_the_copy_is_never_lost(tmp_path, monkeypatch):
    home, _ = _damaged_home_with_old_snapshot(tmp_path)
    keep, committed = update_cmd_maint._keep_replaced_state_db, []

    def copy_then_runtime_writes(state_path):
        kept, runtime = keep(state_path), ProfileOwnership()
        try:
            runtime.reserve([home])  # a starting gateway writes only once it owns the home
        except OwnershipConflict:
            return kept
        with closing(sqlite3.connect(state_path)) as conn, conn:
            conn.execute("CREATE TABLE late AS SELECT 'last committed row' AS name")
        committed.append("last committed row")
        runtime.release(home)
        return kept

    monkeypatch.setattr(update_cmd_maint, "_keep_replaced_state_db", copy_then_runtime_writes)

    update_cmd_maint._verify_and_restore_one_state_db(home, label="default home", snapshot_id=_SNAPSHOT_ID)

    surviving = set()
    for db in [home / "state.db", *home.glob("state.db.replaced-*[0-9]")]:
        with closing(sqlite3.connect(db)) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='late'").fetchone():
                surviving.update(row[0] for row in conn.execute("SELECT name FROM late"))
    assert set(committed) <= surviving


def test_backups_skip_the_kept_copy():
    assert _should_exclude(Path("state.db.replaced-20260101-000000-1"))
    assert _should_exclude(Path("profiles/work/state.db.replaced-20260101-000000-1-wal"))


def test_restore_published_but_damaged_says_the_db_was_replaced(tmp_path, monkeypatch, capsys):
    """#139012: once the snapshot is published the output must say state.db WAS replaced and
    where the old one is, never only "did not complete" as if nothing changed."""
    home, damaged = _damaged_home_with_old_snapshot(tmp_path)

    def publish_bad_bytes(src, dst):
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
