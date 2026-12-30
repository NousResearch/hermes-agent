"""The guard on ``state_meta_touch`` (spec 036, P2 row E8): only an UPDATE that changes ``value`` moves ``updated_at``.

A no-op ``state_meta.set`` (or a ``replace`` whose expected value is the new one) leaves ``updated_at`` as it was and
writes no page to the WAL or the main file; a changed set, a changing replace and the session-list revision bump still
move it."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest

import persistence_assembly
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend, SQLiteV2Store
from persistence.sqlite_v2.housekeeping import projections_maint

_STALE = 1.0          # an updated_at no trigger writes: the touch overwrites it, a guarded no-op keeps it


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


@contextmanager
def _backend(home: Path) -> Iterator[SQLiteV2Store]:
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    try:
        yield backend.open(scope)
    finally:
        backend.close()


@pytest.fixture
def store(home: Path) -> Iterator[SQLiteV2Store]:
    with _backend(home) as handle:
        yield handle


def _stamp(home: Path, key: str) -> float:
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        return conn.execute("SELECT updated_at FROM state_meta WHERE key = ?", (key,)).fetchone()[0]
    finally:
        conn.close()


def _set_stale(home: Path, key: str) -> None:
    """Give ``key``'s row an ``updated_at`` only an untouched row keeps (a direct write of ``updated_at`` alone,
    which the trigger, being ``OF value``, does not see)."""
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        conn.execute("UPDATE state_meta SET updated_at = ? WHERE key = ?", (_STALE, key))
        conn.commit()
    finally:
        conn.close()
    assert _stamp(home, key) == _STALE


def _file_bytes(home: Path) -> dict[str, str]:
    """sha256 of ``state.db`` and its WAL as they stand on disk: any frame or page written changes one of them (a WAL
    restarted after a checkpoint rewrites its header salts)."""
    out = {}
    for name in ("state.db", "state.db-wal"):
        path = home / name
        out[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "absent"
    return out


def test_a_no_op_set_leaves_updated_at_and_writes_no_page(store: SQLiteV2Store, home: Path):
    store.state_meta.set("k", "v")
    _set_stale(home, "k")
    before = _file_bytes(home)
    store.state_meta.set("k", "v")
    assert _stamp(home, "k") == _STALE
    assert _file_bytes(home) == before
    assert store.state_meta.get("k") == "v"


def test_a_changed_set_moves_updated_at(store: SQLiteV2Store, home: Path):
    store.state_meta.set("k", "v")
    _set_stale(home, "k")
    store.state_meta.set("k", "w")
    assert _stamp(home, "k") != _STALE and store.state_meta.get("k") == "w"


def test_a_changing_replace_moves_updated_at_and_a_no_op_replace_does_not(store: SQLiteV2Store, home: Path):
    store.state_meta.set("k", "a")
    _set_stale(home, "k")
    assert store.state_meta.replace("k", "a", "a") is True        # the compare-and-set still reports its match
    assert _stamp(home, "k") == _STALE
    assert store.state_meta.replace("k", "a", "b") is True
    assert _stamp(home, "k") != _STALE and store.state_meta.get("k") == "b"


def test_the_revision_bump_moves_updated_at(store: SQLiteV2Store, home: Path):
    key = projections_maint.SESSION_PROJECTION_REVISION_KEY
    holder = store.holder()
    with holder.write_txn() as conn:
        projections_maint.bump_session_projection_revision(conn)       # inserts '1'
    _set_stale(home, key)
    with holder.write_txn() as conn:
        projections_maint.bump_session_projection_revision(conn)       # '1' to '2' through the upsert's UPDATE
    assert _stamp(home, key) != _STALE
    assert projections_maint.session_projection_revision(holder)[0] == 2


def test_the_trigger_is_declared_with_the_guard(store: SQLiteV2Store, home: Path):
    store.state_meta.set("k", "v")
    conn = sqlite3.connect(str(home / "state.db"))
    try:
        (sql,), = conn.execute("SELECT sql FROM sqlite_schema WHERE type = 'trigger' AND name = 'state_meta_touch'")
    finally:
        conn.close()
    assert "WHEN OLD.value IS NOT NEW.value" in sql
