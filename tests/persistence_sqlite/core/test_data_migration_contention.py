"""A one-time data backfill that lost the write lock to a sibling process must not be lost for good.

``_run_data_migrations`` stamps ``schema_version`` at the end of the chain whether or not each
best-effort backfill ran, and schema init runs on a 1s-timeout connection. A sibling holding the
write lock at that instant made a backfill fail busy; the failure was swallowed and the version
still advanced, so the ``current_version < N`` gate never ran it again.
"""

import json
import sqlite3

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import create_session


def _store_at_version(tmp_path, version):
    path = tmp_path / "state.db"
    holder = StoreHolder(db_path=path)
    holder._execute_write(lambda conn: conn.execute("UPDATE schema_version SET version = ?", (version,)))
    holder.close()
    return path


def test_a_contended_backfill_runs_again_on_the_next_open(tmp_path, monkeypatch):
    path = _store_at_version(tmp_path, 17)
    calls = []
    contended = [True]
    real_backfill = _schema._backfill_gateway_metadata_from_sessions_json

    def contended_during_first_open(holder, cursor):
        calls.append("v18")
        if contended[0]:
            raise sqlite3.OperationalError("database is locked")
        return real_backfill(holder, cursor)

    monkeypatch.setattr(_schema, "_backfill_gateway_metadata_from_sessions_json", contended_during_first_open)

    StoreHolder(db_path=path).close()
    contended[0] = False
    after_first_open = len(calls)
    assert after_first_open >= 1
    StoreHolder(db_path=path).close()
    assert len(calls) == after_first_open + 1, "the next open never retried the contended backfill"
    StoreHolder(db_path=path).close()
    assert len(calls) == after_first_open + 1, "a completed backfill ran again"


def test_a_backfill_contended_once_lands_in_the_same_open(tmp_path, monkeypatch):
    path = _store_at_version(tmp_path, 17)
    calls = []
    real_backfill = _schema._backfill_gateway_metadata_from_sessions_json

    def contended_once(holder, cursor):
        calls.append("v18")
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_backfill(holder, cursor)

    monkeypatch.setattr(_schema, "_backfill_gateway_metadata_from_sessions_json", contended_once)

    StoreHolder(db_path=path).close()
    assert calls == ["v18", "v18"], "the contended backfill waited for another open"
    StoreHolder(db_path=path).close()
    assert calls == ["v18", "v18"], "a completed backfill ran again"


def test_a_real_sibling_write_lock_never_drops_the_subagent_retag(tmp_path, monkeypatch):
    """A sibling holds the write lock while an upgrade open runs the v33 re-tag; it lets go
    before the version stamp (on base) or at the open's lock-patience retry (with the fix).
    Either way the untagged subagent row must end up tagged."""
    path = tmp_path / "state.db"
    holder = StoreHolder(db_path=path)
    create_session(holder, "parent", source="cli")
    create_session(holder, "child", source="subagent")
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET parent_session_id = 'parent', model_config = '{}' WHERE id = 'child'"))
    holder._execute_write(lambda conn: conn.execute("UPDATE schema_version SET version = 32"))
    holder.close()

    sibling = sqlite3.connect(str(path), isolation_level=None)
    sibling.execute("BEGIN IMMEDIATE")

    def release():
        if sibling.in_transaction:
            sibling.execute("COMMIT")

    real_uid_backfill = _schema._advance_message_uid_backfill
    real_close_quietly = StoreHolder._close_connection_quietly

    def uid_backfill_after_release(holder, cursor):
        release()
        return real_uid_backfill(holder, cursor)

    def close_quietly_after_release(conn):
        release()
        return real_close_quietly(conn)

    monkeypatch.setattr(_schema, "_advance_message_uid_backfill", uid_backfill_after_release)
    monkeypatch.setattr(StoreHolder, "_close_connection_quietly", staticmethod(close_quietly_after_release))
    try:
        StoreHolder(db_path=path).close()
    finally:
        release()
        sibling.close()

    raw = sqlite3.connect(str(path))
    try:
        model_config = raw.execute("SELECT model_config FROM sessions WHERE id = 'child'").fetchone()[0]
    finally:
        raw.close()
    assert json.loads(model_config).get("_delegate_from") == "parent"
