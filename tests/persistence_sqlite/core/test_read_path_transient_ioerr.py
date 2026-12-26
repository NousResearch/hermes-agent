"""#100871: a transient SQLITE_IOERR on a warm pooled read connection is retried on the same
connection, then surfaced -- never quarantined, never a close+reopen."""
import sqlite3

import pytest

from persistence.sqlite import _holder
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message, get_messages
from persistence.sqlite.conversation._store.sessions import create_session, get_session


_STATE = {"failures_left": 0, "attempts": 0, "fail_prefix": "SELECT"}  # module-level: the tracking factory subclasses _FlakyReads


class _FlakyReads(sqlite3.Connection):
    """Real SQLite connection whose first N SELECTs fail the way a mid-checkpoint mode=ro reader does."""

    def execute(self, sql, *args, **kwargs):  # type: ignore[override]
        if str(sql).lstrip().upper().startswith(_STATE["fail_prefix"].upper()):
            _STATE["attempts"] += 1
            if _STATE["failures_left"] > 0:
                _STATE["failures_left"] -= 1
                raise sqlite3.OperationalError("disk I/O error")
        return super().execute(sql, *args, **kwargs)


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(_holder, "_READ_ONLY_IOERR_RETRY_BACKOFF_S", 0.0)
    db = StoreHolder(db_path=tmp_path / "state.db")
    create_session(db, "s", "cli")
    if not db._wal_active:
        db.close()
        pytest.skip("read pool needs WAL")
    real_connect = _holder._connect_tracked_db

    def flaky_connect(path, *args, **kwargs):
        if str(path).startswith("file:"):
            kwargs["factory"] = _FlakyReads
        return real_connect(path, *args, **kwargs)

    monkeypatch.setattr(_holder, "_connect_tracked_db", flaky_connect)
    while db._evict_one_idle_read_conn():  # the next read opens through the flaky factory
        pass
    _STATE.update(failures_left=0, attempts=0, fail_prefix="SELECT")
    yield db
    db.close()


def test_transient_ioerr_on_pooled_read_is_retried_on_the_same_connection(db):
    _STATE["failures_left"] = 1
    row = get_session(db, "s")
    assert row is not None and row["id"] == "s"
    assert _STATE["attempts"] == 2  # one failure, one replay
    assert db._db_corrupt is False and db._db_wal_generation_lost is False


def test_persistent_ioerr_propagates_after_the_budget(db):
    _STATE["failures_left"] = 10 ** 6
    with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
        get_session(db, "s")
    assert _STATE["attempts"] == _holder._READ_ONLY_IOERR_RETRY_ATTEMPTS + 1
    assert db._db_corrupt is False  # busy/EIO is not corruption: no quarantine


@pytest.mark.parametrize("include_compacted, fail_prefix, replay", [(False, "SELECT", 2), (True, "WITH page AS", 1)])
def test_transient_ioerr_on_get_messages_is_retried(db, include_compacted, fail_prefix, replay):
    """Both message read paths -- live rows and the deduped display-history CTE -- replay a transient IOERR."""
    append_message(db, "s", "user", "hi")
    # "WITH page AS" names the display CTE itself: _ensure_display_order's SELECT probe runs first and must not
    # absorb the failure, and a reshaped query that no longer runs through the retrying reader fails loudly.
    _STATE.update(failures_left=1, attempts=0, fail_prefix=fail_prefix)
    rows = get_messages(db, "s", include_compacted=include_compacted)
    assert [r["content"] for r in rows] == ["hi"]
    assert _STATE["failures_left"] == 0 and _STATE["attempts"] == 1 + replay  # one failure, one replay (live rows: shape + packed read)
    assert db._db_corrupt is False and db._db_wal_generation_lost is False
