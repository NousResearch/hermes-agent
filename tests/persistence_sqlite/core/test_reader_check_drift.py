"""A reader opened with ``check_drift`` refuses, on its first use, a store that lacks a declared table or column, with
the reason ``StoreAdmin.schema_drift_reason`` gives, read on the reader's own connection. Without it the reader opens
such a store as before."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from hermes_cli.sqlite_safe_read import offline_file_access
from persistence.core.errors import DeclarativeDrift
from persistence_assembly import open_persistence, open_persistence_reader, open_store_admin, profile_scope
from tests.fixtures.storage_holder import omit_session_list_revision
from tests.fixtures.storage_seed import seed_session
from tests.persistence_sqlite.conftest import profile_home


def _store(name: str):
    home = profile_home(name)
    with open_persistence(profile_scope(home=home), eager=True) as store:
        seed_session(store, "s", "cli")
    return home / "state.db"


def _lagging(name: str):
    path = _store(name)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DROP INDEX IF EXISTS idx_sessions_effective_activity")
        omit_session_list_revision(conn)
        conn.execute("ALTER TABLE sessions DROP COLUMN last_read_at")
        conn.commit()
    return path


def test_a_lagging_store_is_refused_with_the_admin_reason():
    path = _lagging("alpha")
    reason = open_store_admin(path).schema_drift_reason()
    assert reason is not None and "last_read_at" in reason
    with open_persistence_reader(path, check_drift=True) as reader:
        with pytest.raises(DeclarativeDrift) as caught:
            reader.ready()
        # The refused open closed its connection: raw access to the file is not blocked by it.
        with offline_file_access(path, what="forensic-backup"):
            pass
    assert str(caught.value) == reason


def test_without_check_drift_a_lagging_store_still_opens():
    path = _lagging("alpha")
    with open_persistence_reader(path) as reader:
        reader.ready()


def test_an_up_to_date_store_opens_with_check_drift():
    path = _store("alpha")
    with open_persistence_reader(path, check_drift=True) as reader:
        assert reader.sessions.first_session_started_at() is not None


def _ready(path):
    with open_persistence_reader(path, check_drift=True) as reader:
        reader.ready()


def test_an_unchanged_store_is_checked_once(monkeypatch):
    from persistence.sqlite import _holder

    path, checks, real = _store("alpha"), [], _holder.declared_schema_drift
    monkeypatch.setattr(_holder, "declared_schema_drift", lambda *a: checks.append(a) or real(*a))
    for _ in range(3):
        _ready(path)
    assert len(checks) == 1


def test_a_store_that_starts_lagging_after_a_clean_check_is_refused_until_caught_up():
    path = _store("alpha")
    _ready(path)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DROP INDEX IF EXISTS idx_sessions_effective_activity")
        omit_session_list_revision(conn)
        conn.execute("ALTER TABLE sessions DROP COLUMN last_read_at")
        conn.commit()
    for _ in range(2):
        with pytest.raises(DeclarativeDrift):
            _ready(path)
    open_store_admin(path, read_only=False).reconcile_drift_for_browse()
    _ready(path)


def test_a_lagging_store_restored_into_a_checked_file_is_refused():
    path, other = _store("alpha"), _lagging("beta")
    _ready(path)
    inode = path.stat().st_ino
    with closing(sqlite3.connect(other)) as source, closing(sqlite3.connect(path)) as target:
        source.backup(target)
    assert path.stat().st_ino == inode
    with pytest.raises(DeclarativeDrift):
        _ready(path)


def test_a_lagging_file_swapped_in_right_after_the_open_is_refused_next_time(monkeypatch):
    from persistence.sqlite import _holder

    path, other = _store("alpha"), _lagging("beta")
    with closing(sqlite3.connect(path)) as conn:
        version = conn.execute("PRAGMA schema_version").fetchone()[0]
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    with closing(sqlite3.connect(other)) as conn:
        conn.execute(f"PRAGMA schema_version = {version}")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    real = _holder.apply_database_pragmas

    def swap(conn, **kwargs):
        real(conn, **kwargs)
        if other.exists():
            conn.execute("PRAGMA schema_version").fetchone()
            other.replace(path)

    monkeypatch.setattr(_holder, "apply_database_pragmas", swap)
    _ready(path)  # still the complete store this connection opened
    with pytest.raises(DeclarativeDrift):
        _ready(path)


def test_a_lagging_file_put_in_place_of_a_checked_store_is_refused():
    path, other = _store("alpha"), _lagging("beta")
    _ready(path)
    with closing(sqlite3.connect(path)) as conn:
        version = conn.execute("PRAGMA schema_version").fetchone()[0]
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    with closing(sqlite3.connect(other)) as conn:
        conn.execute(f"PRAGMA schema_version = {version}")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    other.replace(path)
    with pytest.raises(DeclarativeDrift):
        _ready(path)
