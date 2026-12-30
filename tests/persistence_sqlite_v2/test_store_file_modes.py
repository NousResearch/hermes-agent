"""The modes and links of the sqlite-v2 store files: what a writable open tightens, refuses and leaves alone."""

from __future__ import annotations

import contextlib
import errno
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from persistence.sqlite_v2 import _holder, _registry
from persistence.sqlite_v2._holder import StoreHolder


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


def _raw(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _seed_session(conn, sid: str, *, created_at: float = 1.0, title=None) -> None:
    conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
    conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at, title) VALUES (?, 'uid:1', 'cli', ?, ?)",
                 (sid, created_at, title))


@pytest.mark.platforms("posix")
def test_a_writable_open_tightens_an_existing_store_and_a_read_only_one_does_not(home: Path, monkeypatch):
    monkeypatch.setenv("HERMES_SQLITE_V2_JOB_RUNNER", "0")   # its own writable open would tighten the files too
    files = [home / f"{name}{suffix}" for name in _holder.FILE_KEYS.values() for suffix in ("", "-wal", "-shm")]

    def modes() -> set[int]:
        return {stat.S_IMODE(path.stat().st_mode) for path in files}

    with contextlib.closing(StoreHolder(home / "state.db")) as live:
        for key in _holder.FILE_KEYS:
            with live.write_txn(file=key):               # every file has its -wal and -shm
                pass
        for path in files:
            path.chmod(0o644)
        StoreHolder(home / "state.db", read_only=True).close()
        assert modes() == {0o644}
        StoreHolder(home / "state.db").close()
        assert modes() == {0o600}
        with live.write_txn() as conn:                   # the holder open meanwhile still writes
            _seed_session(conn, "s1")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("name", _holder.FILE_KEYS.values())
@pytest.mark.parametrize("opener", [StoreHolder, _registry.acquire])
def test_a_writable_open_refuses_a_planted_link(home: Path, tmp_path: Path, name: str, opener):
    target = tmp_path / "unmounted" / name
    target.parent.mkdir()
    link = home / name
    link.symlink_to(target)                              # dangling: SQLite would create the file it names
    with pytest.raises(OSError) as caught:
        opener(home / "state.db")
    assert caught.value.errno == errno.ELOOP
    assert not target.exists() and list(home.iterdir()) == [link]
    link.unlink()

    StoreHolder(home / "state.db").close()
    target.write_bytes(b"unrelated")
    target.chmod(0o666)
    for suffix in ("-wal", "-shm"):
        sidecar = home / f"{name}{suffix}"
        sidecar.unlink(missing_ok=True)
        sidecar.symlink_to(target)
        with pytest.raises(OSError) as caught:
            opener(home / "state.db")
        assert caught.value.errno == errno.ELOOP
        assert target.read_bytes() == b"unrelated" and stat.S_IMODE(target.stat().st_mode) == 0o666
        sidecar.unlink()


@pytest.mark.platforms("posix")
def test_a_writable_open_follows_the_operators_own_link_and_keeps_its_targets_mode(home: Path, tmp_path: Path,
                                                                                  monkeypatch):
    StoreHolder(home / "state.db").close()
    raw = _raw(home / "payloads.db")
    raw.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    raw.close()
    for suffix in ("-wal", "-shm"):
        (home / f"payloads.db{suffix}").unlink(missing_ok=True)
    target = tmp_path / "volume" / "payloads.db"
    target.parent.mkdir()
    os.replace(home / "payloads.db", target)
    target.chmod(0o640)
    (home / "payloads.db").symlink_to(target)
    StoreHolder(home / "state.db").close()
    assert (home / "payloads.db").is_symlink() and stat.S_IMODE(target.stat().st_mode) == 0o640

    uid = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: uid + 1)  # the link and its target are now another user's
    with pytest.raises(OSError) as caught:
        StoreHolder(home / "state.db")
    assert caught.value.errno == errno.ELOOP
