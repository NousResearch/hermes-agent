"""Generation guards distinguish rollback sidecars and unknown stat results from WAL loss."""
import errno
import os
from pathlib import Path

import pytest

import sqlite_support
from persistence.sqlite import _holder
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.errors import DeletedWalGenerationError


@pytest.mark.parametrize("action", ["unlink", "replace"])
def test_delete_ignores_residual_shm(tmp_path, monkeypatch, action):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("database:\n  journal_mode: delete\n")
    path = home / "state.db"
    shm = Path(str(path) + "-shm")
    shm.write_bytes(b"residual")
    db = StoreHolder(path)
    try:
        mode = db._read_one("PRAGMA journal_mode")
        assert mode is not None and mode[0] == "delete"
        assert not db._wal_active
        if action == "unlink":
            shm.unlink()
        else:
            replacement = home / "replacement"
            replacement.write_bytes(b"residual")
            replacement.replace(shm)
        db.set_meta("probe", "after")
        assert db.get_meta("probe") == "after"
        assert not db._db_wal_generation_lost
    finally:
        db.close()


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm"])
@pytest.mark.parametrize("fault", [errno.EACCES, errno.EIO, errno.ESTALE])
@pytest.mark.parametrize("persistent", [False, True])
def test_unknown_identity_is_retryable_not_sticky(tmp_path, monkeypatch, caplog, suffix, fault, persistent):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sqlite_support, "is_sqlite_wal_reset_vulnerable", lambda version_info=None: False)
    monkeypatch.setattr(sqlite_support, "resolve_journal_mode", lambda: "wal")
    db = StoreHolder(tmp_path / "state.db")
    try:
        assert db._wal_active
        db.set_meta("probe", "before")
        db._record_db_file_identity()
        target = str(db.db_path) + suffix
        real_stat = os.stat
        attempts = 0

        def faulty_stat(path, *args, **kwargs):
            nonlocal attempts
            if os.fspath(path) == target:
                attempts += 1
                if persistent or attempts == 1:
                    raise OSError(fault, "injected stat failure", target)
            return real_stat(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "stat", faulty_stat)
            if persistent:
                with pytest.raises(OSError) as caught:
                    db.set_meta("probe", "blocked")
                assert caught.value.errno == fault
                assert attempts == 3
            else:
                db.set_meta("probe", "transient recovered")
                assert attempts >= 2
        assert not db._db_wal_generation_lost and not db._db_replaced
        assert "errno=" in caplog.text
        if persistent:
            assert db.get_meta("probe") == "before"
        db.set_meta("probe", "recovered")
        assert db.get_meta("probe") == "recovered"
    finally:
        db.close()


@pytest.mark.parametrize("zero_field", ["st_ino", "st_dev"])
def test_zero_identity_opens_and_writes_without_sticky_flags(tmp_path, monkeypatch, zero_field):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sqlite_support, "is_sqlite_wal_reset_vulnerable", lambda version_info=None: False)
    monkeypatch.setattr(sqlite_support, "resolve_journal_mode", lambda: "wal")
    path = tmp_path / "state.db"
    targets = {str(path) + suffix for suffix in ("", "-wal", "-shm")}
    seen = set()
    real_stat = os.stat

    def zero_identity_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        target = os.fspath(path)
        if target in targets:
            seen.add(target)
            fields = list(result)
            fields[1 if zero_field == "st_ino" else 2] = 0
            return os.stat_result(fields)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", zero_identity_stat)
        db = StoreHolder(path)
        try:
            assert db._wal_active
            db.set_meta("probe", "written with unknown identity")
            assert db.get_meta("probe") == "written with unknown identity"
            assert not db._db_replaced and not db._db_wal_generation_lost
            assert seen == targets
        finally:
            db.close()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("action", ["unlink", "replace"])
def test_real_wal_loss_stays_fail_closed(tmp_path, monkeypatch, action):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sqlite_support, "is_sqlite_wal_reset_vulnerable", lambda version_info=None: False)
    monkeypatch.setattr(sqlite_support, "resolve_journal_mode", lambda: "wal")
    db = StoreHolder(tmp_path / "state.db")
    db.set_meta("probe", "before")
    db._record_db_file_identity()
    wal = Path(str(db.db_path) + "-wal")
    retired = tmp_path / "retired-wal"
    # Keep the original generation named until cleanup; never ask SQLite to use the replacement.
    wal.rename(retired)
    if action == "replace":
        wal.write_bytes(b"different generation")
    try:
        with pytest.raises(DeletedWalGenerationError):
            db.set_meta("probe", "must not commit")
        assert db._db_wal_generation_lost
        if wal.exists():
            wal.unlink()
        retired.rename(wal)
        with pytest.raises(DeletedWalGenerationError):
            db.set_meta("probe", "still refused")
    finally:
        if retired.exists():
            if wal.exists():
                wal.unlink()
            retired.rename(wal)
        db.close()


@pytest.mark.platforms("posix")
def test_unconfirmed_wal_writer_keeps_the_generation_guard(tmp_path, monkeypatch):
    """A blocked open-time probe (#86515) leaves WAL unconfirmed, which is not proof of rollback mode."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sqlite_support, "is_sqlite_wal_reset_vulnerable", lambda version_info=None: False)
    monkeypatch.setattr(sqlite_support, "resolve_journal_mode", lambda: "wal")
    monkeypatch.setattr(_holder, "_on_disk_journal_mode", lambda conn: None)
    db = StoreHolder(tmp_path / "state.db")
    wal = Path(str(db.db_path) + "-wal")
    retired = tmp_path / "retired-wal"
    try:
        assert not db._wal_active
        db.set_meta("probe", "before")
        db._record_db_file_identity()
        wal.rename(retired)
        with pytest.raises(DeletedWalGenerationError):
            db.set_meta("probe", "must not commit")
    finally:
        if retired.exists():
            retired.rename(wal)
        db.close()
