"""Updater restore must publish snapshot rows without replaying the old WAL."""

import os
import shutil
import sqlite3
from pathlib import Path

import pytest

from hermes_cli.update_cmd import (
    _restore_state_db_from_snapshot,
)

OLD_ROWS = 201
SNAPSHOT_ROWS = 400


def _sidecar(db_path: Path, suffix: str) -> Path:
    return db_path.with_name(db_path.name + suffix)


@pytest.fixture()
def live_db_with_hot_wal(tmp_path):
    """A WAL-mode database whose committed rows live in an UNCHECKPOINTED
    ``-wal``, exactly as a force-killed writer leaves them on disk.

    A clean ``close()`` checkpoints and unlinks the WAL, so the on-disk trio is
    copied aside while the connection is still open and put back afterwards.
    """
    live = tmp_path / "state.db"
    holding = tmp_path / "_killed_writer_state"
    holding.mkdir()

    conn = sqlite3.connect(live)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY, name TEXT)")
    conn.executemany(
        "INSERT INTO sessions (name) VALUES (?)",
        [(f"old{i}",) for i in range(OLD_ROWS)],
    )
    conn.commit()
    for suffix in ("", "-wal", "-shm"):
        src = _sidecar(live, suffix)
        if src.exists():
            shutil.copy2(src, holding / (live.name + suffix))
    conn.close()

    for suffix in ("", "-wal", "-shm"):
        held = holding / (live.name + suffix)
        if held.exists():
            shutil.copy2(held, _sidecar(live, suffix))

    assert _sidecar(live, "-wal").exists(), "fixture failed to leave a hot WAL"
    return live


@pytest.fixture()
def snapshot_db(tmp_path):
    """A consistent, checkpointed image owning no WAL — what
    ``backup._safe_copy_db`` produces through ``sqlite3.backup()``."""
    source_path = tmp_path / "_snapshot_source.db"
    snapshot = tmp_path / "state-snapshots" / "20260804-pre-update" / "state.db"
    snapshot.parent.mkdir(parents=True)

    source = sqlite3.connect(source_path)
    source.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY, name TEXT)")
    source.executemany(
        "INSERT INTO sessions (name) VALUES (?)",
        [(f"snap{i}",) for i in range(SNAPSHOT_ROWS)],
    )
    source.commit()
    destination = sqlite3.connect(snapshot)
    source.backup(destination)
    destination.close()
    source.close()
    source_path.unlink()

    assert not _sidecar(snapshot, "-wal").exists()
    return snapshot


@pytest.fixture(autouse=True)
def _isolate_database_holders(monkeypatch):
    # These fixtures own all DB connections. Do not scan other users' /proc FDs.
    monkeypatch.setattr("hermes_cli.backup_restore._foreign_db_holder_pids", lambda path: [])


def _row_count(db_path: Path) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    finally:
        conn.close()


@pytest.mark.parametrize("entrypoint", ["update-helper", "quick-snapshot"])
@pytest.mark.parametrize("damage", ["zeroed", "truncated", "missing", "valid"])
def test_bad_staged_store_copy_refuses_before_touching_live_files(
    live_db_with_hot_wal, snapshot_db, monkeypatch, capsys, entrypoint, damage,
):
    """The real state.db store route must validate its staging copy before publication (#161384)."""
    from hermes_cli import backup
    from hermes_cli import sqlite_safe_read
    from persistence.sqlite.admin import _backup

    live = live_db_with_hot_wal
    before = {suffix: _sidecar(live, suffix).read_bytes() for suffix in ("", "-wal")}
    real_connect = sqlite_safe_read.connect_tracked
    real_copy = _backup._safe_copy_db
    staged_checks = []
    real_verify = _backup.verify_sqlite_integrity

    def fail_destination_open(path, *args, **kwargs):
        if str(path) == str(live):
            raise sqlite3.OperationalError("forced destination-open failure")
        return real_connect(path, *args, **kwargs)

    def copy_then_damage(src, dst, **kwargs):
        copied = real_copy(src, dst, **kwargs)
        if copied and Path(dst).name == ".state.db.snap_restore" and damage != "valid":
            if damage == "missing":
                Path(dst).unlink()
            else:
                Path(dst).write_bytes(bytes(4096) if damage == "zeroed" else b"SQLite format 3\x00")
        return copied

    def verify(path, **kwargs):
        result = real_verify(path, **kwargs)
        if Path(path).name == ".state.db.snap_restore":
            staged_checks.append(result)
        return result

    monkeypatch.setattr(sqlite_safe_read, "connect_tracked", fail_destination_open)
    monkeypatch.setattr(_backup, "_safe_copy_db", copy_then_damage)
    monkeypatch.setattr(_backup, "verify_sqlite_integrity", verify)
    monkeypatch.setattr(_backup, "foreign_state_db_holders", lambda _path: [])
    if entrypoint == "update-helper":
        result = _restore_state_db_from_snapshot(live, snapshot_db)
    else:
        (snapshot_db.parent / "manifest.json").write_text('{"files": ["state.db"]}')
        result = backup.restore_quick_snapshot(snapshot_db.parent.name, hermes_home=live.parent)

    if damage == "valid":
        assert result is True
        assert staged_checks and staged_checks[-1]["valid"] is True
        assert _row_count(live) == SNAPSHOT_ROWS
        assert not live.with_name(".state.db.snap_restore").exists()
        return
    assert result is False
    assert staged_checks and staged_checks[-1]["valid"] is not True
    assert {suffix: _sidecar(live, suffix).read_bytes() for suffix in before} == before
    assert _sidecar(live, "-shm").exists()
    assert not live.with_name(".state.db.snap_restore").exists()
    output = capsys.readouterr().out
    assert "Staged restore copy failed integrity" in output
    assert staged_checks[-1]["message"] in output


def test_torn_restore_is_what_the_guard_prevents(live_db_with_hot_wal, snapshot_db):
    """Pin the SQLite behaviour that makes the guard necessary.

    Copying the snapshot over a database that still owns a hot WAL yields a file
    that reports ``integrity_check`` clean — so the CLI's ``_restored_ok`` test
    passes and it prints success — while serving the OLD row set.
    """
    from hermes_cli.backup import verify_sqlite_integrity

    shutil.copy2(snapshot_db, live_db_with_hot_wal)  # no sidecar clearing

    assert (
        verify_sqlite_integrity(
            live_db_with_hot_wal, check_header=True, run_pragma=True
        ).get("valid")
        is True
    )
    assert _row_count(live_db_with_hot_wal) == OLD_ROWS
    assert _row_count(live_db_with_hot_wal) != SNAPSHOT_ROWS


def test_restore_helper_serves_snapshot_rows_over_a_hot_wal(
    live_db_with_hot_wal, snapshot_db
):
    """The shared restore helper is what both update paths call.

    It must restore and verify as one unit: after it returns, the database
    has to hold the SNAPSHOT's rows even though the destination still owned a
    hot WAL from the corrupt database.
    """
    assert _restore_state_db_from_snapshot(live_db_with_hot_wal, snapshot_db) is True

    assert _row_count(live_db_with_hot_wal) == SNAPSHOT_ROWS
    for suffix in ("-wal", "-shm", "-journal"):
        assert not _sidecar(live_db_with_hot_wal, suffix).exists()


def test_restore_helper_reports_failure_when_the_restored_copy_is_corrupt(tmp_path):
    """A snapshot that does not survive the copy must return False, so the
    caller prints the failure branch instead of claiming success."""
    state_path = tmp_path / "state.db"
    state_path.write_bytes(b"whatever")
    bad_snapshot = tmp_path / "bad-snapshot.db"
    bad_snapshot.write_bytes(b"\x00" * 4096)

    assert _restore_state_db_from_snapshot(state_path, bad_snapshot) is False


def test_restore_helper_propagates_copy_errors(tmp_path):
    """A missing snapshot raises OSError, which both call sites already catch
    and report as 'Auto-restore file copy failed'."""
    state_path = tmp_path / "state.db"
    state_path.write_bytes(b"whatever")

    with pytest.raises(OSError):
        _restore_state_db_from_snapshot(state_path, tmp_path / "does-not-exist.db")


# ── Multi-profile coverage (#97994) ─────────────────────────────────────


def _make_valid_db(path: Path, rows: int) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY, name TEXT)")
    conn.executemany(
        "INSERT INTO sessions (name) VALUES (?)",
        [(str(i),) for i in range(rows)],
    )
    conn.commit()
    conn.close()


def _make_valid_snapshot(home: Path, snap_id: str, rows: int) -> None:
    snap_dir = home / "state-snapshots" / snap_id
    snap_dir.mkdir(parents=True)
    _make_valid_db(snap_dir / "state.db", rows)


def test_post_update_guard_covers_sibling_profiles(tmp_path, monkeypatch, capsys):
    """#97994: the guard must verify + auto-restore EVERY profile's state.db,
    not just the root home's. Pre-update snapshots already cover siblings
    (#66140); the guard was the missing half."""
    from hermes_cli import update_cmd
    from hermes_cli.backup import _sibling_profile_homes

    root_home = tmp_path / "default-home"
    root_home.mkdir()
    sibling_home = tmp_path / "profiles" / "work"
    sibling_home.mkdir(parents=True)

    # Root DB: valid, with its own snapshot — must be left untouched.
    _make_valid_db(root_home / "state.db", 10)
    root_before = (root_home / "state.db").read_bytes()

    # Corrupt only the sessions B-tree; the canonical epoch must remain readable.
    _make_valid_snapshot(sibling_home, "20260901-pre-update", 25)
    state = sibling_home / "state.db"
    _make_valid_db(state, 3)
    with sqlite3.connect(state) as conn:
        page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name='sessions'").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    conn.close()
    with state.open("r+b") as stream:
        stream.seek((page - 1) * page_size)
        stream.write(b"\x00")

    monkeypatch.setattr(update_cmd, "get_hermes_home", lambda: root_home)
    monkeypatch.setattr(
        "hermes_cli.backup._sibling_profile_homes",
        lambda invoking_home: [("work", sibling_home)],
    )
    monkeypatch.setattr("hermes_cli.update_cmd_config._LAST_SIBLING_SNAPSHOTS", {"work": "20260901-pre-update"})

    update_cmd._verify_and_restore_state_dbs_post_update()

    # Sibling restored from ITS snapshot (snap rows, not zeroed bytes).
    assert _row_count(sibling_home / "state.db") == 25
    # Root DB byte-identical — untouched.
    assert (root_home / "state.db").read_bytes() == root_before
    # Operator-visible restore message mentions the profile.
    out = capsys.readouterr().out
    assert "profile work" in out
    assert "✓ Auto-restored from snapshot" in out


def test_post_update_guard_leaves_valid_sibling_dbs_alone(tmp_path, monkeypatch, capsys):
    """A healthy sibling profile must not be touched — the guard only acts
    on corruption."""
    from hermes_cli import update_cmd

    root_home = tmp_path / "default-home"
    root_home.mkdir()
    sibling_home = tmp_path / "profiles" / "work"
    sibling_home.mkdir(parents=True)

    _make_valid_db(root_home / "state.db", 10)
    _make_valid_db(sibling_home / "state.db", 7)
    sibling_before = (sibling_home / "state.db").read_bytes()

    monkeypatch.setattr(update_cmd, "get_hermes_home", lambda: root_home)
    monkeypatch.setattr(
        "hermes_cli.backup._sibling_profile_homes",
        lambda invoking_home: [("work", sibling_home)],
    )

    update_cmd._verify_and_restore_state_dbs_post_update()

    assert (sibling_home / "state.db").read_bytes() == sibling_before
    out = capsys.readouterr().out
    assert "corrupted" not in out


def test_post_update_guard_survives_missing_sibling_snapshot(tmp_path, monkeypatch, capsys):
    """Corrupt sibling with NO snapshot: guard must report and continue,
    never raise into the update tail."""
    from hermes_cli import update_cmd

    root_home = tmp_path / "default-home"
    root_home.mkdir()
    sibling_home = tmp_path / "profiles" / "work"
    sibling_home.mkdir(parents=True)

    _make_valid_db(root_home / "state.db", 10)
    (sibling_home / "state.db").write_bytes(b"\x00" * 4096)

    monkeypatch.setattr(update_cmd, "get_hermes_home", lambda: root_home)
    monkeypatch.setattr(
        "hermes_cli.backup._sibling_profile_homes",
        lambda invoking_home: [("work", sibling_home)],
    )

    # Must not raise even though no snapshot exists to restore from.
    update_cmd._verify_and_restore_state_dbs_post_update()

    out = capsys.readouterr().out
    assert "corrupted" in out
    # Still corrupt (no snapshot) — but the guard completed cleanly.
    assert (sibling_home / "state.db").read_bytes() == b"\x00" * 4096


# ── A held or locked state.db is not a corrupt one (#147938) ────────────


def _hold(monkeypatch, held: Path):
    """The raw header read of *held* fails the way a Windows sharing violation (or a live
    connection in this process) makes it fail, while SQLite itself can still read the file."""
    from persistence.sqlite.admin import _backup

    real = _backup.read_header_bytes_preopen
    monkeypatch.setattr(_backup, "read_header_bytes_preopen",
                        lambda path, **kw: None if Path(path) == held else real(path, **kw))


@pytest.mark.parametrize("snapshot_id", [None, "20260715-pre-update"])
def test_locked_live_db_is_never_rolled_back(tmp_path, monkeypatch, capsys, snapshot_id):
    from hermes_cli import update_cmd

    home = tmp_path / "home"
    home.mkdir()
    _make_valid_db(home / "state.db", 10)
    _make_valid_snapshot(home, "20260715-pre-update", 25)  # months old
    before = (home / "state.db").read_bytes()
    monkeypatch.setattr(update_cmd, "get_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", lambda invoking_home: [])
    _hold(monkeypatch, home / "state.db")

    update_cmd._verify_and_restore_state_dbs_post_update(snapshot_id)

    assert (home / "state.db").read_bytes() == before
    out = capsys.readouterr().out
    assert "corrupted" not in out and "Auto-restore" not in out


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="root and Windows read mode-0 files")
def test_unreadable_and_unopenable_db_is_indeterminate(tmp_path, monkeypatch, capsys):
    """chmod 000 stands in for a hard Windows lock: neither the raw read nor SQLite can open it."""
    from hermes_cli import update_cmd
    from hermes_cli.backup import verify_sqlite_integrity

    home = tmp_path / "home"
    home.mkdir()
    state = home / "state.db"
    _make_valid_db(state, 10)
    _make_valid_snapshot(home, "20260715-pre-update", 25)
    monkeypatch.setattr(update_cmd, "get_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", lambda invoking_home: [])
    state.chmod(0)
    try:
        assert verify_sqlite_integrity(state)["valid"] is None
        update_cmd._verify_and_restore_state_dbs_post_update("20260715-pre-update")
    finally:
        state.chmod(0o600)

    assert _row_count(state) == 10
    out = capsys.readouterr().out
    assert "verification deferred" in out and "Auto-restore" not in out


def test_corrupt_db_is_not_restored_from_an_older_update_snapshot(tmp_path, monkeypatch, capsys):
    """With no snapshot from THIS update, an old one on disk must never replace the live DB."""
    from hermes_cli import update_cmd

    home = tmp_path / "home"
    home.mkdir()
    (home / "state.db").write_bytes(b"\x00" * 4096)
    _make_valid_snapshot(home, "20260715-pre-update", 25)
    monkeypatch.setattr(update_cmd, "get_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", lambda invoking_home: [])

    update_cmd._verify_and_restore_state_dbs_post_update(None)

    assert (home / "state.db").read_bytes() == b"\x00" * 4096
    out = capsys.readouterr().out
    assert "corrupted" in out and "left unchanged" in out and "Auto-restored" not in out


def test_restore_is_reported_by_sqlite_not_by_a_refused_header_read(tmp_path, monkeypatch):
    """The restore succeeded; a header read refused right after it must not report a failure."""
    from hermes_cli import backup_restore

    state = tmp_path / "state.db"
    _make_valid_db(state, 3)
    _make_valid_snapshot(tmp_path, "20261120-pre-update", 25)
    real_restore = backup_restore._safe_restore_db

    def restore_then_hold(src, dst):  # the runtime reopens state.db as soon as it is back
        ok = real_restore(src, dst)
        _hold(monkeypatch, dst)
        return ok

    monkeypatch.setattr(backup_restore, "_safe_restore_db", restore_then_hold)
    snap = tmp_path / "state-snapshots" / "20261120-pre-update" / "state.db"
    assert _restore_state_db_from_snapshot(state, snap) is True
    assert _row_count(state) == 25


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="root and Windows read mode-0 files")
def test_snapshot_unverifiable_at_restore_time_says_why(tmp_path, capsys):
    """The caller prints "see the restore diagnostic above", so a snapshot that stops verifying
    between the caller's check and the restore must leave that diagnostic, not a silent False."""
    state = tmp_path / "state.db"
    _make_valid_db(state, 3)
    _make_valid_snapshot(tmp_path, "20261120-pre-update", 25)
    snap = tmp_path / "state-snapshots" / "20261120-pre-update" / "state.db"
    snap.chmod(0)
    try:
        assert _restore_state_db_from_snapshot(state, snap) is False
    finally:
        snap.chmod(0o600)
    assert "20261120-pre-update did not verify" in capsys.readouterr().out
    assert _row_count(state) == 3


@pytest.mark.parametrize("fault", ["missing", "no-search-permission"])
def test_live_db_that_could_not_be_stat_is_never_rolled_back(tmp_path, monkeypatch, capsys, fault):
    """exists() passed, then stat() failed for a moment: nothing was examined, so this update's own
    snapshot must not replace a healthy DB holding rows written after it."""
    from hermes_cli import backup, update_cmd
    from persistence.sqlite.admin import _backup

    if fault == "no-search-permission" and (os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0)):
        pytest.skip("needs a non-root POSIX directory search-permission denial")
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    state = home / "state.db"
    _make_valid_db(state, 1)
    snapshot_id = backup.create_quick_snapshot(label="pre-update", hermes_home=home)
    assert snapshot_id and _row_count(home / "state-snapshots" / snapshot_id / "state.db") == 1
    conn = sqlite3.connect(state)
    try:
        conn.execute("INSERT INTO sessions (name) VALUES ('after-snapshot')")
        conn.commit()
    finally:
        conn.close()
    before = state.read_bytes()
    real_verify = _backup.verify_sqlite_integrity
    verdicts = []

    def verify_while_unreachable(path, **kwargs):  # a real OS error, only for the first live check
        if verdicts or Path(path) != state:
            return real_verify(path, **kwargs)
        if fault == "missing":
            parked = state.rename(home / "parked.db")
            try:
                verdicts.append(real_verify(path, **kwargs))
            finally:
                parked.rename(state)
        else:
            mode = home.stat().st_mode
            home.chmod(0)
            try:
                verdicts.append(real_verify(path, **kwargs))
            finally:
                home.chmod(mode)
        return verdicts[-1]

    monkeypatch.setattr(_backup, "verify_sqlite_integrity", verify_while_unreachable)
    monkeypatch.setattr(update_cmd, "get_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", lambda invoking_home: [])

    update_cmd._verify_and_restore_state_dbs_post_update(snapshot_id)

    out = capsys.readouterr().out
    assert len(verdicts) == 1 and verdicts[0]["valid"] is False and verdicts[0]["size"] is None
    assert state.read_bytes() == before and _row_count(state) == 2, out
    assert "verification deferred" in out and "Auto-restore" not in out


@pytest.mark.parametrize("damage", ["zeroed_header", "short_main_file"])
def test_damaged_main_file_readable_through_its_wal_is_never_rolled_back(
        live_db_with_hot_wal, monkeypatch, capsys, damage):
    """A crashed writer's WAL can still serve every committed row while the main file's header
    is damaged or the file is short: SQLite reads it, so restoring over it loses those rows (#140053)."""
    from hermes_cli import update_cmd

    home = live_db_with_hot_wal.parent
    with open(live_db_with_hot_wal, "r+b") as main_file:
        if damage == "zeroed_header":
            main_file.write(b"\x00" * 16)
        else:
            main_file.truncate(64)
    _make_valid_snapshot(home, "20260715-pre-update", 25)
    monkeypatch.setattr(update_cmd, "get_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", lambda invoking_home: [])

    update_cmd._verify_and_restore_state_dbs_post_update("20260715-pre-update")

    out = capsys.readouterr().out
    assert _row_count(live_db_with_hot_wal) == OLD_ROWS, out
    assert "corrupted" not in out and "Auto-restore" not in out


def test_short_main_file_served_by_a_large_wal_keeps_the_scan_limit(live_db_with_hot_wal):
    """The bounded check is chosen by what SQLite will walk, not by the main file's 64 bytes: a
    WAL serving more than ``max_bytes`` gets the cheap schema probe, not a full integrity_check."""
    from hermes_cli.backup import verify_sqlite_integrity

    with open(live_db_with_hot_wal, "r+b") as main_file:
        main_file.truncate(64)

    check = verify_sqlite_integrity(live_db_with_hot_wal, max_bytes=4096)

    assert check["valid"] is True and "skipped PRAGMA integrity_check" in check["message"], check


def test_restore_line_carries_the_snapshot_timestamp(tmp_path, monkeypatch, capsys):
    from hermes_cli import update_cmd

    home = tmp_path / "stamp-home"
    home.mkdir()
    _make_valid_db(home / "state.db", 3)
    state = home / "state.db"
    with sqlite3.connect(state) as conn:
        page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name='sessions'").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    with state.open("r+b") as stream:
        stream.seek((page - 1) * page_size)
        stream.write(b"\x00")

    _make_valid_snapshot(home, "20261129-121530-pre-update", 25)
    monkeypatch.setattr(update_cmd, "get_hermes_home", lambda: home)
    update_cmd._verify_and_restore_state_dbs_post_update("20261129-121530-pre-update")

    out = capsys.readouterr().out
    assert "✓ Auto-restored from snapshot 20261129-121530-pre-update" in out
    assert "snapshot taken 2026-11-29 12:15:30 UTC" in out


def test_oversized_state_db_warns_it_wont_be_auto_restored(tmp_path, capsys):
    from hermes_cli.backup import create_quick_snapshot

    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  provider: openrouter\n")
    (home / "cron").mkdir()
    (home / "cron" / "jobs.json").write_text('{"jobs": []}\n')
    with sqlite3.connect(str(home / "state.db")) as conn:
        conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, data TEXT)")
        conn.execute("INSERT INTO sessions VALUES ('a', ?)", ("x" * 4096,))

    snap_id = create_quick_snapshot(label="oversized-warn", hermes_home=home, max_file_size=1024, keep=2)
    assert snap_id is not None
    out = capsys.readouterr().out
    assert "state.db is not in this snapshot" in out
    assert "`hermes backup`" in out
