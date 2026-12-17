"""Responses store file modes at the SQLite open boundary."""
import sqlite3
import stat
from pathlib import Path

import pytest

from gateway.platforms.api_server_response_store import ResponseStore


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("layout", ["new", "existing"])
def test_owner_only_before_sqlite_open(tmp_path, monkeypatch, layout):
    target = tmp_path / "responses.db"
    files = [target]
    if layout != "new":
        files.extend(Path(f"{target}{suffix}") for suffix in ("-wal", "-shm", "-journal"))
        for path in files:
            path.touch()
            path.chmod(0o644)

    connect = sqlite3.connect
    modes = []

    def observe(database, **kwargs):
        if Path(database).resolve() == target.resolve():
            modes.extend(oct(stat.S_IMODE(p.stat().st_mode)) if p.exists() else None for p in files)
        return connect(database, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", observe)
    store = ResponseStore(db_path=str(target))
    try:
        assert modes == ["0o600"] * len(files)
        store.put("resp_1", {"id": "resp_1"})
    finally:
        store.close()
    reopened = ResponseStore(db_path=str(target))
    try:
        assert reopened.get("resp_1") == {"id": "resp_1"}
    finally:
        reopened.close()
