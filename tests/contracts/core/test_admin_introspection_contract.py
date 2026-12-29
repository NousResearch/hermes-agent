"""The admin's path-targeted introspection: a file's recorded schema version and its table names."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from persistence import STORE_FAILURES, CorruptStoreError, StoreContention
from persistence.core.admin import PHYSICAL_ADMIN, AdminUnsupported
from persistence_assembly import store_schema_version


def _admin(backend, target):
    admin = backend.open_store_admin(target)
    if not backend.capabilities.physical_admin:
        # CONTRACT: a backend without physical admin answers the door; neither verb runs there.
        assert isinstance(admin, AdminUnsupported) and admin.capability == PHYSICAL_ADMIN
        return None
    return admin


def _file(path: Path, *statements: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        for statement in statements:
            conn.execute(statement)
        conn.commit()
    return path


def test_a_store_reports_its_version_and_tables(backend, scope_a, tmp_path):
    admin = _admin(backend, scope_a)
    if admin is None:
        return
    backend.open(scope_a)
    backend.begin_epoch(scope_a, "instance-a")
    path = tmp_path / "copy" / "state.db"
    path.parent.mkdir()
    assert admin.backup_to(path)
    # CONTRACT: a store this release created records this release's schema version and holds the session tables.
    assert admin.schema_version_of(path, timeout_s=1) == store_schema_version()
    assert {"schema_version", "sessions", "messages"} <= admin.table_names_of(path, timeout_s=1)


@pytest.mark.parametrize("value", ["NULL", "'seven'", "7.5"])
def test_a_version_that_is_not_an_integer_reads_as_none(backend, tmp_path, value):
    path = _file(tmp_path / "state.db", "CREATE TABLE schema_version (version INTEGER)",
                 f"INSERT INTO schema_version VALUES ({value})")
    admin = _admin(backend, path)
    if admin is None:
        return
    # CONTRACT: a recorded value that is not an integer, or no row at all, is None, never an error.
    assert admin.schema_version_of(path, timeout_s=1) is None


def test_an_empty_version_table_reads_as_none(backend, tmp_path):
    path = _file(tmp_path / "state.db", "CREATE TABLE schema_version (version INTEGER)")
    admin = _admin(backend, path)
    if admin is None:
        return
    assert admin.schema_version_of(path, timeout_s=1) is None


def test_a_file_without_the_version_table_lists_its_tables_and_refuses_a_version(backend, tmp_path):
    path = _file(tmp_path / "state.db", "CREATE TABLE kv (k)", "CREATE TABLE notes (n)")
    admin = _admin(backend, path)
    if admin is None:
        return
    assert admin.table_names_of(path, timeout_s=1) == frozenset({"kv", "notes"})
    # CONTRACT: no version table is a store error, never None (None means "the file records no valid version").
    with pytest.raises(STORE_FAILURES):
        admin.schema_version_of(path, timeout_s=1)


def test_missing_and_unreadable_files_raise_the_store_errors(backend, tmp_path):
    missing = tmp_path / "absent" / "state.db"
    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"not a database" * 512)
    admin = _admin(backend, missing)
    if admin is None:
        return
    for verb in (admin.schema_version_of, admin.table_names_of):
        # CONTRACT: a file that is missing or not a database raises the typed family; a file that is not a
        # database is corrupt.
        with pytest.raises(STORE_FAILURES):
            verb(missing, timeout_s=1)
        with pytest.raises(CorruptStoreError):
            verb(garbage, timeout_s=1)
    assert not missing.exists() and not missing.parent.exists()



@pytest.mark.parametrize("resolve_raises", [False, True], ids=["real-loop", "resolve-raises"])
def test_a_symlink_loop_raises_the_store_errors(backend, tmp_path, monkeypatch, resolve_raises):
    loop = tmp_path / "state.db"
    loop.symlink_to(loop)
    admin = _admin(backend, tmp_path / "other.db")
    if admin is None:
        return
    if resolve_raises:
        # Python 3.11 and 3.12 raise RuntimeError resolving a loop; pin that path on every interpreter.
        from persistence.sqlite.admin import _backup

        def loops(path):
            raise RuntimeError(f"Symlink loop from {str(path)!r}")

        monkeypatch.setattr(_backup, "read_only_db_uri", loops)
    for verb in (admin.schema_version_of, admin.table_names_of):
        # CONTRACT: a path that cannot be opened raises the typed family, whatever the interpreter reports.
        with pytest.raises(STORE_FAILURES):
            verb(loop, timeout_s=1)

def test_a_locked_file_raises_contention_after_the_timeout(backend, tmp_path):
    path = _file(tmp_path / "state.db", "CREATE TABLE schema_version (version INTEGER)",
                 "INSERT INTO schema_version VALUES (7)")
    admin = _admin(backend, path)
    if admin is None:
        return
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        for verb in (admin.schema_version_of, admin.table_names_of):
            # CONTRACT: a lock held past the caller's timeout is contention, told apart from damage, and the read
            # gives up near that timeout rather than SQLite's 5 s default.
            started = time.monotonic()
            with pytest.raises(StoreContention):
                verb(path, timeout_s=0.1)
            assert time.monotonic() - started < 2
        writer.rollback()
    assert admin.schema_version_of(path, timeout_s=0.1) == 7


def test_a_lock_released_within_the_timeout_is_waited_out(backend, tmp_path):
    path = _file(tmp_path / "state.db", "CREATE TABLE schema_version (version INTEGER)",
                 "INSERT INTO schema_version VALUES (7)")
    admin = _admin(backend, path)
    if admin is None:
        return
    for verb, expected in ((admin.schema_version_of, 7), (admin.table_names_of, frozenset({"schema_version"}))):
        locked = threading.Event()

        def hold_briefly() -> None:
            with closing(sqlite3.connect(path, isolation_level=None)) as writer:
                writer.execute("BEGIN EXCLUSIVE")
                locked.set()
                time.sleep(0.3)  # health: allow HX013 -- no signal shows the reader waiting on the lock; hold it long enough that it must
                writer.rollback()

        holder = threading.Thread(target=hold_briefly)
        holder.start()
        try:
            assert locked.wait(5)
            # CONTRACT: the read waits up to the caller's timeout for a lock instead of failing at once.
            assert verb(path, timeout_s=5) == expected
        finally:
            holder.join()


def test_reading_never_changes_the_file(backend, tmp_path):
    path = _file(tmp_path / "state.db", "CREATE TABLE schema_version (version INTEGER)",
                 "INSERT INTO schema_version VALUES (7)")
    admin = _admin(backend, path)
    if admin is None:
        return
    before = path.read_bytes()
    admin.schema_version_of(path, timeout_s=1)
    admin.table_names_of(path, timeout_s=1)
    assert path.read_bytes() == before
