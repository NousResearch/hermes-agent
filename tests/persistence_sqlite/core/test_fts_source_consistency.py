"""Detect external-content trigram source/index drift (#86027)."""

import contextlib
import sqlite3

import pytest

from persistence.core.admin import HealthCheckUnavailable
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state import repair
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session


def _make_db(path):
    holder = StoreHolder(path)
    try:
        if not holder._trigram_available:
            pytest.skip("trigram tokenizer unavailable")
        sid = create_session(holder, "fts-source-test", "cli")
        append_message(
            holder, sid, role="user",
            content="canonical searchable phrase",
        )
    finally:
        holder.close()


def _canonical(path):
    with contextlib.closing(sqlite3.connect(path)) as conn:
        return tuple(
            conn.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()
            for table in ("sessions", "messages")
        )


def _strict_check(conn):
    conn.execute(
        "INSERT INTO messages_fts_trigram"
        "(messages_fts_trigram, rank) "
        "VALUES('integrity-check', 1)"
    )


def _plant_source_drift(path):
    # Deterministic equivalent of tokenizer/version disagreement.
    # Preserve the canonical row but index different text for it.
    with contextlib.closing(sqlite3.connect(path)) as conn:
        rowid = conn.execute(
            "SELECT id FROM messages"
        ).fetchone()[0]

        conn.execute(
            "INSERT INTO messages_fts_trigram"
            "(messages_fts_trigram) VALUES('delete-all')"
        )

        conn.execute(
            "INSERT INTO messages_fts_trigram"
            "(rowid, content, tool_name) VALUES (?, ?, NULL)",
            (rowid, "unrelated stale indexed text"),
        )

        conn.commit()

        assert conn.execute(
            "PRAGMA integrity_check"
        ).fetchall() == [("ok",)]

        conn.execute(
            "INSERT INTO messages_fts_trigram"
            "(messages_fts_trigram) VALUES('integrity-check')"
        )

        with pytest.raises(sqlite3.DatabaseError):
            _strict_check(conn)

        conn.rollback()


def test_repair_detects_source_drift(tmp_path):
    path = tmp_path / "state.db"
    _make_db(path)
    _plant_source_drift(path)

    before = _canonical(path)

    reason = repair._db_opens_cleanly(path)

    assert reason is not None, (
        "external trigram source mismatch was missed"
    )
    assert not isinstance(reason, HealthCheckUnavailable)
    assert "source consistency" in reason

    report = repair.repair_state_db_schema(path, backup=True)

    assert report["repaired"], report
    assert report["strategy"] == "rebuild_fts", report
    assert report["backup_path"]
    assert _canonical(path) == before
    assert repair._db_opens_cleanly(path) is None

    with contextlib.closing(sqlite3.connect(path)) as conn:
        _strict_check(conn)
        conn.rollback()

        assert conn.execute(
            "SELECT count(*) FROM messages_fts_trigram "
            "WHERE messages_fts_trigram MATCH 'canonical'"
        ).fetchone()[0] == 1

        assert conn.execute(
            "SELECT count(*) FROM messages_fts_trigram "
            "WHERE messages_fts_trigram MATCH 'unrelated'"
        ).fetchone()[0] == 0

    repeat = repair.repair_state_db_schema(path, backup=True)

    assert repeat["strategy"] == "already_healthy"
    assert repeat["backup_path"] is None
    assert _canonical(path) == before


def test_healthy_index_is_not_rebuilt(tmp_path):
    path = tmp_path / "state.db"
    _make_db(path)

    before = _canonical(path)

    assert repair._db_opens_cleanly(path) is None

    report = repair.repair_state_db_schema(path, backup=True)

    assert report["strategy"] == "already_healthy"
    assert report["backup_path"] is None
    assert _canonical(path) == before


def test_deferred_backfill_is_not_misclassified(tmp_path):
    path = tmp_path / "state.db"
    _make_db(path)

    with contextlib.closing(sqlite3.connect(path)) as conn:
        rowid = conn.execute(
            "SELECT max(id) FROM messages"
        ).fetchone()[0]

        conn.execute(
            "INSERT INTO messages_fts_trigram"
            "(messages_fts_trigram) VALUES('delete-all')"
        )

        conn.executemany(
            "INSERT OR REPLACE INTO state_meta(key,value) VALUES (?,?)",
            [
                ("fts_rebuild_high_water", str(rowid)),
                ("fts_rebuild_progress", "0"),
            ],
        )

        conn.commit()

    before = _canonical(path)

    assert repair._db_opens_cleanly(path) is None
    assert _canonical(path) == before


@pytest.mark.parametrize(
    "code",
    [
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_IOERR,
        sqlite3.SQLITE_FULL,
        sqlite3.SQLITE_READONLY,
    ],
)
def test_probe_error_is_not_classified_as_corruption(
    tmp_path, monkeypatch, code
):
    path = tmp_path / "state.db"
    _make_db(path)

    before = _canonical(path)
    original = repair._connect_repair_durable

    class ConnectionProxy:
        def __init__(self, conn):
            self.conn = conn

        def __getattr__(self, name):
            return getattr(self.conn, name)

        def execute(self, sql, *args, **kwargs):
            if "integrity-check" in sql and "rank" in sql:
                error = sqlite3.OperationalError(
                    "simulated environmental failure"
                )
                error.sqlite_errorcode = code
                raise error

            return self.conn.execute(sql, *args, **kwargs)

    def connect(*args, **kwargs):
        return ConnectionProxy(original(*args, **kwargs))

    with monkeypatch.context() as patch:
        patch.setattr(
            repair, "_connect_repair_durable", connect
        )

        reason = repair._db_opens_cleanly(path)

        assert isinstance(reason, HealthCheckUnavailable)
        assert "source consistency" in str(reason)

    assert _canonical(path) == before
    assert repair._db_opens_cleanly(path) is None
