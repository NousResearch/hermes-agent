"""Quarantine of a live store holder after structural (non-FTS) corruption.

Field evidence (the #90837 lost/reordered-page-write class): a gateway kept
retrying writes for ~50 minutes after ``gateway_routing`` reported
``database disk image is malformed``; on SIGTERM the close-time
``PRAGMA wal_checkpoint(PASSIVE)`` then wrote 15 pages to the wrong page
numbers (page 1 received a ``messages_fts_trigram_data`` leaf) and the file
stopped opening at all. Once structural corruption is observed on a handle
the only safe policy is to stop touching the file.
"""

import sqlite3

import pytest

from persistence import PersistenceError
from persistence.sqlite import _registry as holders
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.errors import (
    DeletedWalGenerationError,
    StateDbCorruptError,
    StateDbReplacedError,
)
from persistence.sqlite.admin import SQLiteStoreAdmin
from persistence.sqlite.admin._maintenance import _optimize_fts
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.search import rebuild_fts
from persistence.sqlite.conversation._store.sessions import create_session, get_session


class _MalformedConn:
    """Connection proxy whose every execute reports bare SQLITE_CORRUPT."""

    def __init__(self, real_conn):
        self._real = real_conn

    def execute(self, *args, **kwargs):
        raise sqlite3.DatabaseError("database disk image is malformed")

    def __getattr__(self, name):
        return getattr(self._real, name)


class TestQuarantineAfterStructuralCorruption:
    def test_structural_corruption_sets_sticky_flag_and_raises_typed(self, tmp_path):
        db = StoreHolder(tmp_path / "state.db")
        real_conn = db._conn
        try:
            create_session(db, "s1", "cli", model="test")
            db._conn = _MalformedConn(real_conn)
            with pytest.raises(StateDbCorruptError, match="malformed") as excinfo:
                create_session(db, "s2", "cli", model="test")
            assert isinstance(excinfo.value.__cause__, sqlite3.DatabaseError)
            assert db._db_corrupt is True
            # Structural damage must never be mistaken for FTS-scoped damage.
            assert db._fts_stale is False
        finally:
            db._conn = real_conn
            db.close()


class _RecordingConn:
    """Connection proxy that records every SQL text and delegates."""

    def __init__(self, real_conn):
        self._real = real_conn
        self.recorded = []

    def execute(self, sql, *args, **kwargs):
        self.recorded.append(str(sql))
        return self._real.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _quarantined_db(tmp_path):
    """A store holder whose first corrupt write already tripped the quarantine."""
    db = StoreHolder(tmp_path / "state.db")
    real_conn = db._conn
    create_session(db, "s1", "cli", model="test")
    db._conn = _MalformedConn(real_conn)
    with pytest.raises(StateDbCorruptError):
        create_session(db, "s2", "cli", model="test")
    db._conn = real_conn
    assert db._db_corrupt is True
    return db, real_conn


class TestQuarantinedHandleStopsTouchingTheFile:
    def test_subsequent_writes_fail_fast_without_touching_connection(self, tmp_path):
        db, real_conn = _quarantined_db(tmp_path)
        recorder = _RecordingConn(real_conn)
        db._conn = recorder
        try:
            with pytest.raises(StateDbCorruptError):
                create_session(db, "s3", "cli", model="test")
            assert recorder.recorded == []
        finally:
            db._conn = real_conn
            db.close()

    def test_close_skips_wal_checkpoint_when_quarantined(self, tmp_path, caplog):
        db, real_conn = _quarantined_db(tmp_path)
        recorder = _RecordingConn(real_conn)
        db._conn = recorder
        with caplog.at_level("WARNING", logger="hermes_state"):
            db.close()
        assert not any("wal_checkpoint" in sql for sql in recorder.recorded)
        assert db._conn is None

    def test_close_disables_sqlite_internal_checkpoint_on_py312(self, tmp_path):
        """Quarantine must also stop SQLite's own last-connection checkpoint.

        Skipping the explicit PRAGMA is not enough: sqlite3.Connection.close()
        runs an internal PASSIVE checkpoint and unlinks -wal/-shm unless
        SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE is set (Connection.setconfig,
        Python 3.12+). On 3.11 the switch is unavailable: skip there.
        """
        flag = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)
        db = StoreHolder(tmp_path / "state.db")
        if flag is None or not hasattr(db._conn, "setconfig"):
            db.close()
            pytest.skip("SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE needs Python 3.12+")
        real_conn = db._conn
        create_session(db, "s1", "cli", model="test")
        assert real_conn.getconfig(flag) is False
        db._conn = _MalformedConn(real_conn)
        with pytest.raises(StateDbCorruptError):
            create_session(db, "s2", "cli", model="test")
        db._conn = real_conn
        # _halt_db_corrupt armed the no-checkpoint-on-close switch.
        assert real_conn.getconfig(flag) is True
        db.close()

    def test_close_retires_unclosed_when_checkpoint_cannot_be_disabled(
        self, tmp_path, monkeypatch, caplog
    ):
        """The <3.12 half of the same hazard: with no setconfig the quarantine's
        skipped PRAGMA still happens implicitly inside Connection.close(). The
        lost-generation path retires the connection unclosed on such a runtime;
        the quarantine branch must agree (#146297)."""
        db, real_conn = _quarantined_db(tmp_path)
        retired = []
        monkeypatch.setattr(
            "persistence.sqlite._holder._close_time_checkpoint_configurable", lambda: False
        )
        db._retire_connection = retired.append
        recorder = _RecordingConn(real_conn)
        db._conn = recorder
        try:
            with caplog.at_level("WARNING"):
                db.close()
            assert recorder.recorded == []  # no explicit PRAGMA...
            assert retired == [recorder]  # ...and no implicit one either: pinned, not closed
            assert db._conn is None
            assert db._connection_pinned is True
            assert real_conn.execute("SELECT 1").fetchone()[0] == 1  # retired open, never closed
        finally:
            real_conn.close()

    def test_reopen_after_close_refused_when_quarantined(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        db, _real_conn = _quarantined_db(tmp_path)
        db.close()
        reopen = MagicMock()
        monkeypatch.setattr("persistence.sqlite._holder._connect_tracked_db", reopen)
        with pytest.raises(StateDbCorruptError, match="structural corruption"):
            create_session(db, "s4", "cli", model="test")
        reopen.assert_not_called()
        # The read fallback after close() goes through the same reopen path.
        with pytest.raises(StateDbCorruptError, match="refusing to reopen"):
            get_session(db, "s1")
        reopen.assert_not_called()


class TestQuarantineScope:
    def test_fts_scoped_corruption_does_not_trip_flag(self, tmp_path):
        """Corrupt FTS shadow tables keep the existing fail-open detach path."""
        path = tmp_path / "state.db"
        db = StoreHolder(path)
        create_session(db, "s1", "cli", model="test")
        append_message(db, "s1", role="user", content="hello world")
        raw = sqlite3.connect(str(path))
        raw.execute(
            "UPDATE messages_fts_data SET block = X'DEADBEEFDEADBEEFDEADBEEFDEADBEEF'"
        )
        raw.commit()
        raw.close()
        try:
            append_message(db, "s1", role="user", content="healed append")
            assert db._db_corrupt is False
            assert db._fts_stale is True
            assert db._fts_enabled is False
        finally:
            db.close()

    @pytest.mark.platforms("posix")
    def test_replaced_file_takes_precedence_over_corrupt(self, tmp_path):
        import os

        live = tmp_path / "state.db"
        other = tmp_path / "other.db"
        db = StoreHolder(live)
        real_conn = db._conn
        try:
            create_session(db, "s1", "cli", model="test")
            if db._db_file_identity is None:
                pytest.skip("filesystem does not expose st_dev/st_ino")
            alt = StoreHolder(other)
            create_session(alt, "other", "cli")
            alt.close()
            os.replace(other, live)
            db._conn = _MalformedConn(real_conn)
            with pytest.raises(StateDbReplacedError):
                create_session(db, "s2", "cli", model="test")
            assert db._db_replaced is True
            assert db._db_corrupt is False
        finally:
            db._conn = real_conn
            db.close()

    def test_classify_persistence_error_maps_quarantine_to_corrupt(self):
        from persistence.sqlite._state.errors import _STATE_DB_CORRUPT_MSG, classify_persistence_error

        assert classify_persistence_error(StateDbCorruptError("x")) == "corrupt"
        # The stringified form (RPC boundaries) must classify the same way.
        assert classify_persistence_error(_STATE_DB_CORRUPT_MSG) == "corrupt"


@pytest.fixture
def _clean_registry():
    holders.close_all()
    holders._generations.clear()
    holders._retired.clear()
    yield holders
    holders.close_all()
    holders._generations.clear()
    holders._retired.clear()


class TestSharedRegistry:
    def test_holders_share_quarantine_and_close_all_skips_checkpoint(
        self, tmp_path, _clean_registry
    ):
        registry = _clean_registry
        path = tmp_path / "state.db"
        holder_a = registry.acquire(path)
        holder_b = registry.acquire(path)
        assert holder_a is holder_b
        real_conn = holder_a._conn
        create_session(holder_a, "s1", "cli", model="test")

        holder_a._conn = _MalformedConn(real_conn)
        with pytest.raises(StateDbCorruptError):
            create_session(holder_a, "s2", "cli", model="test")
        recorder = _RecordingConn(real_conn)
        holder_b._conn = recorder

        with pytest.raises(StateDbCorruptError):
            create_session(holder_b, "s3", "cli", model="test")

        registry.close_all()
        assert not any("wal_checkpoint" in sql for sql in recorder.recorded)
        assert holder_a._conn is None


_QUARANTINE_FLAGS = [
    ("_db_corrupt", StateDbCorruptError),
    ("_db_replaced", StateDbReplacedError),
    ("_db_wal_generation_lost", DeletedWalGenerationError),
]


def _force_flag(db, flag_name):
    setattr(db, flag_name, True)
    if flag_name == "_db_corrupt":
        db._db_corrupt_reason = "forced for test"


def _clear_flag(db, flag_name):
    setattr(db, flag_name, False)
    if flag_name == "_db_corrupt":
        db._db_corrupt_reason = ""


class TestVacuumAndMaintenanceRespectQuarantine:
    """vacuum()/optimize_fts() must check the same
    quarantine flags _execute_write does before touching the connection.

    Without this, `hermes sessions vacuum`/`optimize` and the default-on
    ``maybe_auto_prune_and_vacuum`` auto-maintenance could run VACUUM /
    FTS5 'optimize' / an explicit WAL checkpoint directly over a
    structurally damaged, replaced, or split-WAL-generation file: turning
    a contained, diagnosable corruption into an amplified, unrecoverable
    one (the exact class of damage the quarantine exists to prevent).
    """

    @pytest.mark.parametrize("flag_name,expected_exc", _QUARANTINE_FLAGS)
    def test_vacuum_refuses_when_quarantined(self, tmp_path, flag_name, expected_exc):
        path = tmp_path / "state.db"
        db = holders.acquire(path)  # the admin's VACUUM runs on the registry's writer for the file
        real_conn = db._conn
        try:
            create_session(db, "s1", "cli", model="test")
            append_message(db, "s1", role="user", content="hello world")
            recorder = _RecordingConn(real_conn)
            db._conn = recorder
            _force_flag(db, flag_name)
            with pytest.raises(PersistenceError, check=lambda exc: isinstance(exc.__cause__, expected_exc)):
                SQLiteStoreAdmin(path, read_only=False).vacuum()
            assert recorder.recorded == []
        finally:
            _clear_flag(db, flag_name)
            db._conn = real_conn
            holders.release(db)

    @pytest.mark.parametrize("flag_name,expected_exc", _QUARANTINE_FLAGS)
    def test_optimize_fts_refuses_when_quarantined(self, tmp_path, flag_name, expected_exc):
        db = StoreHolder(tmp_path / "state.db")
        real_conn = db._conn
        try:
            create_session(db, "s1", "cli", model="test")
            append_message(db, "s1", role="user", content="hello world")
            recorder = _RecordingConn(real_conn)
            db._conn = recorder
            _force_flag(db, flag_name)
            with pytest.raises(expected_exc):
                _optimize_fts(db)
            assert recorder.recorded == []
        finally:
            _clear_flag(db, flag_name)
            db._conn = real_conn
            db.close()

    @pytest.mark.parametrize("flag_name,expected_exc", _QUARANTINE_FLAGS)
    def test_rebuild_fts_refuses_when_quarantined(self, tmp_path, flag_name, expected_exc):
        """rebuild_fts() is reachable outside _execute_write's own quarantine check: the gateway's
        FTS-corruption transcript-retry path (gateway/session_transcript.py::_rebuild_fts_once)
        calls it directly. Unlike optimize_fts ("merges existing segments"), rebuild_fts "discards
        and recreates the index data entirely" (strictly more destructive) so it must refuse at
        least as eagerly."""
        db = StoreHolder(tmp_path / "state.db")
        real_conn = db._conn
        try:
            create_session(db, "s1", "cli", model="test")
            append_message(db, "s1", role="user", content="hello world")
            recorder = _RecordingConn(real_conn)
            db._conn = recorder
            _force_flag(db, flag_name)
            with pytest.raises(expected_exc):
                rebuild_fts(db)
            assert recorder.recorded == []
        finally:
            _clear_flag(db, flag_name)
            db._conn = real_conn
            db.close()


def _intact_main_with_damaged_wal(tmp_path):
    """Intact checkpointed main file, newer frames only in -wal, then the -wal rewritten through a
    lossy UTF-8 round trip behind the handle's back, with no read in between (#146297 scenario B)."""
    db = StoreHolder(tmp_path / "state.db")
    create_session(db, "s1", "cli", model="test")
    for i in range(50):
        append_message(db, "s1", role="user", content=f"baseline {i} " + "x" * 400)
    db._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for i in range(150):
        append_message(db, "s1", role="user", content=f"wal {i} " + "y" * 400 + " \u2713")
    wal = tmp_path / "state.db-wal"
    lossy = wal.read_text(encoding="utf-8-sig", errors="ignore")
    wal.write_text(lossy, encoding="utf-8")
    return db


def _main_file_quick_check(tmp_path):
    copy = tmp_path / "copy"
    copy.mkdir(exist_ok=True)
    (copy / "state.db").write_bytes((tmp_path / "state.db").read_bytes())
    conn = sqlite3.connect(copy / "state.db")
    try:
        return conn.execute("PRAGMA quick_check").fetchone()[0]
    except sqlite3.DatabaseError as exc:
        return str(exc)
    finally:
        conn.close()


class TestUnobservedDamagedWalNeverCheckpointed:
    def test_periodic_checkpoint_skips_a_damaged_wal(self, tmp_path):
        db = _intact_main_with_damaged_wal(tmp_path)
        try:
            db._try_wal_checkpoint()
            assert _main_file_quick_check(tmp_path) == "ok"
        finally:
            db.close()

    def test_close_checkpoints_neither_explicitly_nor_implicitly(self, tmp_path):
        db = _intact_main_with_damaged_wal(tmp_path)
        db.close()
        assert _main_file_quick_check(tmp_path) == "ok"
