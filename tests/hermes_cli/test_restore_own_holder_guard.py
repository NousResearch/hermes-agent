"""Regression tests: restore paths must fail closed under an IN-PROCESS
live connection to the destination database (#90837 / #90950 own-holder gap).

The foreign-pid scan (`_foreign_db_holder_pids`) excludes the calling
process by design, so before the fix both restore paths would unlink the
destination DB and its -wal/-shm sidecars while THIS process held a tracked
connection — leaving the process on deleted-inode fds (the split-brain
fingerprint from issue #90837's field reports).
"""

import os
import sqlite3
import sys

import pytest

from hermes_cli import backup as backup_mod
from hermes_cli import backup_restore as backup_restore_mod
from hermes_cli import update_cmd
from hermes_cli.sqlite_safe_read import connect_tracked


def _make_db(path, marker):
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (v TEXT)")
    conn.execute("INSERT INTO t VALUES (?)", (marker,))
    conn.commit()
    conn.close()


def _read_marker(path):
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("SELECT v FROM t LIMIT 1").fetchone()[0]
    finally:
        conn.close()


def _own_deleted_fds(db_path):
    """Deleted descriptors for this database or one of its journal sidecars."""
    if not sys.platform.startswith("linux"):
        return []
    targets = {f"{db_path.resolve()}{suffix} (deleted)" for suffix in ("", "-wal", "-shm", "-journal")}
    out = []
    fd_dir = f"/proc/{os.getpid()}/fd"
    for fd in os.listdir(fd_dir):
        try:
            target = os.readlink(f"{fd_dir}/{fd}")
        except OSError:
            continue
        if target in targets:
            out.append(target)
    return out


@pytest.fixture
def live_held_db(tmp_path):
    """A WAL-mode dst held open by a tracked connection in this process,
    with a corrupt header so the backup-API restore path genuinely fails
    (which is what routes _safe_restore_db into its unlink+move fallback)."""
    dst = tmp_path / "state.db"
    src = tmp_path / "snap.db"
    _make_db(src, "snapshot-good")
    _make_db(dst, "live-old")
    held = connect_tracked(
        dst, connect_fn=sqlite3.connect, check_same_thread=False
    )
    held.execute("PRAGMA journal_mode=WAL")
    held.execute("INSERT INTO t VALUES ('held-write')")
    held.commit()
    assert (tmp_path / "state.db-wal").exists()
    with open(dst, "r+b") as fh:  # offline-fixture mutation, doomed file
        fh.write(b"\x00" * 100)
    try:
        yield src, dst
    finally:
        try:
            held.close()
        except Exception:
            pass


def test_safe_restore_fallback_refuses_under_own_live_connection(live_held_db):
    src, dst = live_held_db
    wal = dst.with_name(dst.name + "-wal")
    wal_ino = wal.stat().st_ino

    assert backup_restore_mod._safe_restore_db(src, dst) is False

    # The held generation must survive: same WAL inode, no deleted-fd ghosts.
    assert wal.exists() and wal.stat().st_ino == wal_ino
    assert _own_deleted_fds(dst) == []


def test_update_autorestore_refuses_under_own_live_connection(
    live_held_db, capsys
):
    src, dst = live_held_db
    wal = dst.with_name(dst.name + "-wal")
    wal_ino = wal.stat().st_ino

    assert update_cmd._restore_state_db_from_snapshot(dst, src) is False

    out = capsys.readouterr().out
    assert "Auto-restore refused" in out
    assert wal.exists() and wal.stat().st_ino == wal_ino
    assert _own_deleted_fds(dst) == []


def test_safe_restore_fallback_still_works_without_holder(tmp_path):
    # A genuinely non-runtime store has no canonical authority epoch to preserve.
    dst = tmp_path / "projects.db"
    src = tmp_path / "snap.db"
    _make_db(src, "snapshot-good")
    _make_db(dst, "live-old")
    with open(dst, "r+b") as fh:
        fh.write(b"\x00" * 100)

    assert backup_restore_mod._safe_restore_db(src, dst) is True
    assert _read_marker(dst) == "snapshot-good"


def test_safe_restore_fallback_refuses_when_holder_scan_is_inconclusive(tmp_path, monkeypatch):
    # An unfinished scan (no psutil, unreadable /proc, a failed Restart
    # Manager call) is "unknown", not "no holders": the inode swap must wait.
    from persistence.sqlite.admin import _doctor

    dst = tmp_path / "projects.db"
    src = tmp_path / "snap.db"
    _make_db(src, "snapshot-good")
    _make_db(dst, "live-old")
    with open(dst, "r+b") as fh:
        fh.write(b"\x00" * 100)
    before = dst.read_bytes()
    monkeypatch.setattr(
        _doctor, "foreign_state_db_holders", lambda path: [(-1, "open-file scan unavailable")]
    )

    assert backup_restore_mod._safe_restore_db(src, dst) is False
    assert dst.read_bytes() == before


def test_safe_restore_refuses_unreadable_canonical_epoch(tmp_path, caplog):
    dst, src = tmp_path / "state.db", tmp_path / "snapshot.db"
    _make_db(src, "snapshot-good")
    dst.write_bytes(b"unreadable canonical epoch")
    before = dst.read_bytes(), src.read_bytes()
    assert backup_mod._safe_restore_db(src, dst) is False
    assert (dst.read_bytes(), src.read_bytes()) == before
    assert "separate output" in caplog.text

    # Public whole-profile restore must not report success from an unrelated
    # config copy while refusing the canonical database.
    dst.unlink()
    _make_db(dst, "snapshot-good")
    config = tmp_path / "config.yaml"
    config.write_text("model: snapshot-model\n")
    snapshot = backup_mod.create_quick_snapshot(hermes_home=tmp_path)
    assert snapshot is not None
    config.write_text("model: current-model\n")
    dst.write_bytes(b"unreadable canonical epoch")
    before = config.read_bytes(), dst.read_bytes()
    assert backup_mod.restore_quick_snapshot(snapshot, hermes_home=tmp_path) is False
    assert (config.read_bytes(), dst.read_bytes()) == before


def test_update_autorestore_still_works_without_holder(tmp_path):
    dst = tmp_path / "state.db"
    src = tmp_path / "snap.db"
    _make_db(src, "snapshot-good")
    _make_db(dst, "live-old")
    # Stale WAL from a crashed writer must still be cleared.
    dst.with_name(dst.name + "-wal").write_bytes(b"\x00" * 1024)
    # Keep the canonical epoch readable; header corruption now requires salvage.
    assert update_cmd._restore_state_db_from_snapshot(dst, src) is True
    assert _read_marker(dst) == "snapshot-good"
    assert not dst.with_name(dst.name + "-wal").exists()


def test_safe_restore_fallback_preserves_destination_when_sidecar_is_not_a_file(tmp_path):
    """A directory on the journal path must refuse the fallback restore of a
    non-store database before the live file is touched (#181298's second copy)."""
    dst = tmp_path / "projects.db"
    src = tmp_path / "snap.db"
    _make_db(src, "snapshot-good")
    _make_db(dst, "live-old")
    with open(dst, "r+b") as fh:
        fh.write(b"\x00" * 100)
    before = dst.read_bytes()
    (tmp_path / "projects.db-journal").mkdir()

    assert backup_restore_mod._safe_restore_db(src, dst) is False
    assert dst.read_bytes() == before
    assert (tmp_path / "projects.db-journal").is_dir()
