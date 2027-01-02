"""Responses store file modes at the SQLite open boundary."""
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from gateway.platforms.api_server_response_store import ResponseStore


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("layout", ["new", "existing", "linked"])
def test_owner_only_before_sqlite_open(tmp_path, monkeypatch, layout):
    target = tmp_path / "responses.db"
    files = [target]
    if layout != "new":
        files.extend(Path(f"{target}{suffix}") for suffix in ("-wal", "-shm", "-journal"))
        for path in files:
            path.touch()
            path.chmod(0o644)

    database_path = target
    if layout == "linked":
        database_path = tmp_path / "profile" / "responses.db"
        database_path.parent.mkdir()
        database_path.symlink_to(target)

    connect = sqlite3.connect
    modes = []

    def observe(database, **kwargs):
        if Path(database) == target.resolve():
            modes.extend(oct(stat.S_IMODE(p.stat().st_mode)) if p.exists() else None for p in files)
        return connect(database, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", observe)
    store = ResponseStore(db_path=str(database_path))
    try:
        assert store._db_path == str(database_path)
        assert modes == ["0o600"] * len(files)
        store.put("resp_1", {"id": "resp_1"})
    finally:
        store.close()
    reopened = ResponseStore(db_path=str(database_path))
    try:
        assert reopened.get("resp_1") == {"id": "resp_1"}
    finally:
        reopened.close()


def _assert_memory_store(target, monkeypatch):
    connect = sqlite3.connect
    opened = []

    def observe(database, **kwargs):
        opened.append(database)
        return connect(database, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", observe)
    store = ResponseStore(db_path=str(target))
    try:
        assert opened == [":memory:"]
        store.put("resp_1", {"id": "resp_1"})
        assert store.get("resp_1") == {"id": "resp_1"}
    finally:
        store.close()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("suffix,mode", [
    ("-wal", 0o644), ("-journal", 0o600), ("-journal", 0o644), ("-shm", 0o644),
])
def test_nonregular_sidecar_uses_memory(tmp_path, monkeypatch, suffix, mode):
    sidecar = tmp_path / f"responses.db{suffix}"
    marker = tmp_path / "marker"
    marker.touch()
    marker.chmod(mode)
    if suffix == "-shm":
        sidecar.mkdir(mode=0o700)
    else:
        sidecar.symlink_to(marker)
    _assert_memory_store(tmp_path / "responses.db", monkeypatch)
    assert stat.S_IMODE(marker.stat().st_mode) == mode


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("layout", ["unchanged_mode", "missing_main"])
def test_unconfirmed_main_still_prepares_journal(tmp_path, monkeypatch, layout):
    target = tmp_path / "responses.db"
    journal = tmp_path / "responses.db-journal"
    journal.touch()
    journal.chmod(0o644)
    if layout == "unchanged_mode":
        target.touch()
        target.chmod(0o644)
        chmod = os.chmod

        def keep_main_mode(path, mode, **kwargs):
            if path != target.resolve():
                chmod(path, mode, **kwargs)

        monkeypatch.setattr(os, "chmod", keep_main_mode)
    else:
        monkeypatch.setattr("gateway.platforms.api_server_response_store.secure_db_files",
                            lambda *args, **kwargs: None)

    _assert_memory_store(target, monkeypatch)
    assert stat.S_IMODE(journal.stat().st_mode) == 0o600


@pytest.mark.platforms("posix")
def test_failed_creation_still_prepares_sidecars(tmp_path, monkeypatch):
    target = tmp_path / "responses.db"
    files = [Path(f"{target}{suffix}") for suffix in ("-wal", "-shm", "-journal")]
    for path in files:
        path.touch()
        path.chmod(0o644)
    original_open = os.open

    def deny_creation(path, flags, *args, **kwargs):
        if path == target.resolve() and flags & os.O_CREAT:
            raise PermissionError
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny_creation)
    _assert_memory_store(target, monkeypatch)
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in files)

@pytest.mark.platforms("posix")
def test_memory_fallback_with_delete_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("database:\n  journal_mode: delete\n", encoding="utf-8")
    (tmp_path / "responses.db-shm").symlink_to(tmp_path / "unused")
    _assert_memory_store(tmp_path / "responses.db", monkeypatch)

def test_only_disk_fallback_warns_about_temporary_history(tmp_path, caplog):
    ResponseStore(db_path=":memory:").close()
    ResponseStore(db_path=str(tmp_path / "healthy.db")).close()
    assert "memory only" not in caplog.text

    caplog.clear()
    ResponseStore(db_path=str(tmp_path)).close()  # A directory cannot be opened as a database.
    assert "memory only" in caplog.text
    assert "restart" in caplog.text
    assert str(tmp_path) not in caplog.text
