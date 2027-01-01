"""A sqlite-v2 store runs only in WAL, so where the current store would keep a file out of WAL, sqlite-v2 refuses to open
and says why. A store already in WAL keeps opening, as the current store's does."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

import persistence_assembly
import sqlite_support
from persistence import PersistenceError
from persistence.sqlite_v2 import _ddl, _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2._holder import StoreHolder
from sqlite_support import WalUnsupportedError


@pytest.fixture(autouse=True)
def configure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Set ``database.journal_mode`` in the profile's config.yaml."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return lambda mode: (home / "config.yaml").write_text(f"database:\n  journal_mode: {mode}\n", encoding="utf-8")


def _mode(path: Path) -> str:
    with closing(sqlite3.connect(str(path))) as conn:
        return conn.execute("PRAGMA journal_mode").fetchone()[0]


def _assert_refused(tmp_path: Path, reason: str) -> None:
    home = tmp_path / "store"
    with pytest.raises(WalUnsupportedError, match=reason):
        StoreHolder(home / "state.db").close()
    assert list(home.iterdir()) == []


def test_a_new_store_is_refused_when_the_user_turned_wal_off(tmp_path: Path, configure):
    configure("delete")
    _assert_refused(tmp_path, "database.journal_mode is delete")


@pytest.mark.parametrize("check, reason", [
    ("is_sqlite_wal_reset_vulnerable", "WAL-reset bug"),
    ("path_on_cross_vm_fs", "virtiofs/9p"),
    ("_path_on_network_fs", "network filesystem"),
])
def test_a_new_store_is_refused_where_the_current_store_avoids_wal(tmp_path: Path, monkeypatch, check: str, reason: str):
    monkeypatch.setattr(sqlite_support, check, lambda *_: True)
    _assert_refused(tmp_path, reason)


def test_a_network_filesystem_is_allowed_when_the_user_chose_wal(tmp_path: Path, monkeypatch, configure):
    monkeypatch.setattr(sqlite_support, "_path_on_network_fs", lambda *_: True)
    configure("wal")
    StoreHolder(tmp_path / "state.db").close()
    assert _mode(tmp_path / "state.db") == "wal"


def test_a_store_already_in_wal_still_opens_after_wal_is_turned_off(tmp_path: Path, configure):
    StoreHolder(tmp_path / "state.db").close()
    configure("delete")
    StoreHolder(tmp_path / "state.db").close()
    assert {_mode(tmp_path / name) for name in _ddl.FILES} == {"wal"}


def test_an_existing_file_outside_wal_is_not_switched_when_wal_is_turned_off(tmp_path: Path, configure):
    StoreHolder(tmp_path / "state.db").close()
    with closing(sqlite3.connect(str(tmp_path / "state.db"))) as conn:
        assert conn.execute("PRAGMA journal_mode = DELETE").fetchone()[0] == "delete"
    configure("delete")
    with pytest.raises(WalUnsupportedError, match="database.journal_mode is delete"):
        StoreHolder(tmp_path / "state.db").close()
    assert _mode(tmp_path / "state.db") == "delete"


@pytest.mark.parametrize("own, active", [("delete", "wal"), ("wal", "delete")])
def test_a_lazy_open_follows_the_stores_own_journal_mode(tmp_path: Path, configure, own: str, active: str):
    home = tmp_path / "store"
    home.mkdir()
    (home / "config.yaml").write_text(f"database:\n  journal_mode: {own}\n", encoding="utf-8")
    configure(active)
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    try:
        backend.open(scope).ready()
        opened = True
    except PersistenceError as exc:
        assert "database.journal_mode is delete" in str(exc)
        opened = False
    finally:
        backend.close()
        _registry.close_all()
    assert opened is (own == "wal")                       # sqlite-v2 runs only in WAL, so "delete" is a refusal


def _initialize(conn: sqlite3.Connection) -> None:
    _ddl.initialize(conn, "state.db", store_id="s", now=1.0, file_generation="g",
                    begin=lambda: conn.execute("BEGIN IMMEDIATE"))


def test_initialize_refuses_a_blank_file_when_wal_is_turned_off(tmp_path: Path, configure):
    configure("delete")
    with closing(sqlite3.connect(str(tmp_path / "state.db"), isolation_level=None)) as conn:
        with pytest.raises(WalUnsupportedError, match="database.journal_mode is delete"):
            _initialize(conn)
        assert _ddl.is_blank(conn)


def test_a_file_sqlite_keeps_out_of_wal_without_an_error_is_refused():
    # An in-memory database answers the pragma as a macOS NFS or SMB mount does: no error, and not WAL.
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as conn:
        with pytest.raises(WalUnsupportedError, match="stayed in journal mode memory"):
            _initialize(conn)
        assert _ddl.is_blank(conn)
