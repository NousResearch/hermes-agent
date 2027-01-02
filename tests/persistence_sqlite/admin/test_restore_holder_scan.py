"""The backup admin's unlink+move restore fallback refuses when the holder scan cannot answer.

The fallback replaces the destination inode and deletes its sidecars, which splits the database
under any process that still holds it. A scan that could not finish (no psutil, an unreadable
/proc, a failed Windows Restart Manager call) is "unknown", never "no holders".
"""

import os
import sqlite3

import pytest

from persistence.sqlite.admin import _backup


def _make_db(path, marker):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t (v TEXT)")
        conn.execute("INSERT INTO t VALUES (?)", (marker,))
    conn.close()


def test_fallback_restore_refuses_when_holder_scan_is_inconclusive(tmp_path, monkeypatch):
    src, dst = tmp_path / "snapshot.db", tmp_path / "state.db"
    _make_db(src, "snapshot")
    _make_db(dst, "live")
    with open(dst, "r+b") as fh:  # a damaged header makes the backup-API route fail into the fallback
        fh.write(b"\x00" * 100)
    before = dst.read_bytes()
    monkeypatch.setattr(_backup, "foreign_state_db_holders", lambda path: [(-1, "open-file scan unavailable")])

    assert _backup._restore_db_pages(src, dst) is False
    assert dst.read_bytes() == before


@pytest.mark.parametrize("blocked", [False, True])
def test_fallback_restore_preserves_destination_when_sidecar_is_not_a_file(tmp_path, monkeypatch, blocked):
    """A directory on the journal path must refuse the restore before the live file is touched."""
    src, dst = tmp_path / "snapshot.db", tmp_path / "state.db"
    _make_db(src, "snapshot")
    _make_db(dst, "live")
    monkeypatch.setattr(_backup, "foreign_state_db_holders", lambda path: [])
    if blocked:
        (tmp_path / "state.db-journal").mkdir()

    assert _backup._replace_db_file(src, dst, None, 0o600) is not blocked
    if blocked:
        (tmp_path / "state.db-journal").rmdir()
    assert dst.is_file()
    with sqlite3.connect(dst) as conn:
        assert conn.execute("SELECT v FROM t").fetchone() == ("live" if blocked else "snapshot",)


def test_fallback_restore_still_clears_stale_regular_sidecars(tmp_path, monkeypatch):
    """A regular stale WAL describes the replaced database and must not survive the restore."""
    src, dst = tmp_path / "snapshot.db", tmp_path / "state.db"
    _make_db(src, "snapshot")
    _make_db(dst, "live")
    monkeypatch.setattr(_backup, "foreign_state_db_holders", lambda path: [])
    for suffix in ("-wal", "-shm", "-journal"):
        (tmp_path / f"state.db{suffix}").write_bytes(b"stale")

    assert _backup._replace_db_file(src, dst, None, 0o600) is True
    for suffix in ("-wal", "-shm", "-journal"):
        assert not (tmp_path / f"state.db{suffix}").exists()
    with sqlite3.connect(dst) as conn:
        assert conn.execute("SELECT v FROM t").fetchone() == ("snapshot",)


def test_fallback_restore_failure_keeps_destination_and_sidecars(tmp_path, monkeypatch):
    """If installing the snapshot fails, the sidecars move back: rows that exist
    only in the WAL must not be lost by a restore that reports False."""
    src, dst = tmp_path / "snapshot.db", tmp_path / "state.db"
    _make_db(src, "snapshot")
    _make_db(dst, "live")
    monkeypatch.setattr(_backup, "foreign_state_db_holders", lambda path: [])
    for suffix in ("-wal", "-shm"):
        (tmp_path / f"state.db{suffix}").write_bytes(b"live" + suffix.encode())
    real_replace = os.replace

    def failing_replace(src_path, dst_path):
        if os.fspath(dst_path) == os.fspath(dst):
            raise OSError("destination cannot be replaced")
        return real_replace(src_path, dst_path)

    monkeypatch.setattr(_backup.os, "replace", failing_replace)

    assert _backup._replace_db_file(src, dst, None, 0o600) is False
    for suffix in ("-wal", "-shm"):
        assert (tmp_path / f"state.db{suffix}").read_bytes() == b"live" + suffix.encode()
        assert not (tmp_path / f"state.db{suffix}.restore-stale").exists()
    with sqlite3.connect(dst) as conn:
        assert conn.execute("SELECT v FROM t").fetchone() == ("live",)
