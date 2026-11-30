"""A one-time data backfill that lost the write lock to a sibling process must not be lost for good.

``_run_data_migrations`` stamps ``schema_version`` at the end of the chain, and schema init runs on a
1s-timeout connection. A sibling holding the write lock at that instant made a backfill fail busy;
the failure was swallowed and the version still advanced, so the ``current_version < N`` gate never
ran it again.
"""

import json
import sqlite3

import pytest

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema_ddl import SCHEMA_VERSION
from persistence.sqlite.conversation._store.sessions import create_session


def _store_at_version(tmp_path, version):
    path = tmp_path / "state.db"
    holder = StoreHolder(db_path=path)
    holder._execute_write(lambda conn: conn.execute("UPDATE schema_version SET version = ?", (version,)))
    holder.close()
    return path


def _schema_version(path):
    raw = sqlite3.connect(str(path))
    try:
        return raw.execute("SELECT version FROM schema_version").fetchone()[0]
    finally:
        raw.close()


def test_a_contended_backfill_reruns_before_the_version_stamp(tmp_path, monkeypatch):
    path = _store_at_version(tmp_path, 17)
    stamps_seen = []
    real_backfill = _schema._backfill_gateway_metadata_from_sessions_json

    def contended_once(holder, cursor):
        stamps_seen.append(cursor.execute("SELECT version FROM schema_version").fetchone()[0])
        if len(stamps_seen) == 1:
            raise sqlite3.OperationalError("database is locked")
        return real_backfill(holder, cursor)

    monkeypatch.setattr(_schema, "_backfill_gateway_metadata_from_sessions_json", contended_once)

    StoreHolder(db_path=path).close()
    assert stamps_seen == [17, 17], "the contended backfill was not rerun before the version moved on"
    assert _schema_version(path) == SCHEMA_VERSION
    StoreHolder(db_path=path).close()
    assert len(stamps_seen) == 2, "a completed backfill ran again"


@pytest.mark.parametrize("error", [sqlite3.OperationalError("no such function: json_set"), ValueError("bad sessions.json")])
def test_a_backfill_this_runtime_cannot_run_is_still_skipped(tmp_path, monkeypatch, error):
    path = _store_at_version(tmp_path, 17)
    calls = []

    def unrunnable(holder, cursor):
        calls.append("v18")
        raise error

    monkeypatch.setattr(_schema, "_backfill_gateway_metadata_from_sessions_json", unrunnable)

    StoreHolder(db_path=path).close()
    assert _schema_version(path) == SCHEMA_VERSION
    StoreHolder(db_path=path).close()
    assert calls == ["v18"], "a non-lock failure must not re-run on every open"


def test_a_prompt_dedupe_paused_by_contention_finishes_before_the_version_stamp(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    holder = StoreHolder(db_path=path)
    for sid in ("a", "b"):
        create_session(holder, sid, source="cli")
    holder._execute_write(lambda conn: conn.execute("UPDATE sessions SET system_prompt = 'prompt ' || id"))
    holder._execute_write(lambda conn: conn.execute("UPDATE schema_version SET version = 24"))
    holder.close()
    calls = []
    real_store = StoreHolder._store_system_prompt

    def contended_on_second_row(cursor, prompt):
        calls.append(prompt)
        if len(calls) == 2:
            raise sqlite3.OperationalError("database is locked")
        return real_store(cursor, prompt)

    monkeypatch.setattr(StoreHolder, "_store_system_prompt", staticmethod(contended_on_second_row))

    StoreHolder(db_path=path).close()
    raw = sqlite3.connect(str(path))
    try:
        inline = raw.execute("SELECT COUNT(*) FROM sessions WHERE system_prompt IS NOT NULL").fetchone()[0]
    finally:
        raw.close()
    assert inline == 0, "rows the contended dedupe had not reached stayed inline for good"
    assert _schema_version(path) == SCHEMA_VERSION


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
