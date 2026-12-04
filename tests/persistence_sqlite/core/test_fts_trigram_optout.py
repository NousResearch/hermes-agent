"""``sessions.trigram: false`` retires the optional substring/CJK index family.

The trigram tokenizer emits one token per 3-character window, so the index costs several
times the text it covers (measured 572 MB indexing 87 MB on a 5 GB store). Word search stays
on ``messages_fts`` (unicode61) either way; substring/CJK queries fall back to the LIKE routes.
An operator who never needs them should not pay that, and the opt-out must be stable across
store opens — not a one-shot purge that the next ``_init_fts`` resurrects.
"""

import sqlite3

import pytest

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema import (
    _drop_fts_trigram_family,
    _fts_trigram_opted_out,
)
from persistence.sqlite._schema_ddl import FTS_SQL, FTS_TRIGRAM_SQL


def _objects(conn, like):
    return sorted(
        row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE name LIKE ? "
            "AND type IN ('table','view','trigger')", (like,),
        )
    )


def _fixture_conn():
    """A store-shaped DB with both FTS families built, without a real state.db."""
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, "
        "content TEXT, tool_name TEXT, tool_calls TEXT)"
    )
    conn.execute("CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT, model_config TEXT)")
    conn.execute("CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT)")
    conn.executescript(FTS_TRIGRAM_SQL)
    conn.executescript(FTS_SQL)
    return conn


class TestTrigramOptOutFlag:
    def test_reads_the_sessions_section_at_call_time(self, monkeypatch):
        assert _schema._FTS_TRIGRAM_OPT_OUT_KEY == "sessions.trigram"

        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda *a, **k: {"sessions": {"trigram": False}},
        )
        assert _fts_trigram_opted_out() is True

        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda *a, **k: {"sessions": {"trigram": True}},
        )
        assert _fts_trigram_opted_out() is False

    def test_a_broken_config_never_drops_the_index(self, monkeypatch):
        def _boom(*a, **k):
            raise RuntimeError("config unreadable")

        monkeypatch.setattr("hermes_cli.config.load_config", _boom)
        # Fails closed on the safe side: an unreadable config keeps today's behaviour.
        assert _fts_trigram_opted_out() is False


class TestTrigramFamilyPurge:
    def test_purge_removes_the_whole_family_and_keeps_the_base_index(self):
        conn = _fixture_conn()
        assert len(_objects(conn, "messages_fts_trigram%")) == 9

        removed = _drop_fts_trigram_family(conn.cursor())
        conn.commit()

        assert len(removed) == 9
        assert _objects(conn, "messages_fts_trigram%") == []
        # The word index is untouched and still answers.
        assert len(_objects(conn, "messages_fts%")) == 9
        conn.execute("INSERT INTO sessions VALUES('s1','cli',NULL)")
        conn.execute("INSERT INTO messages VALUES(1,'s1','user','hello world','',NULL)")
        assert conn.execute(
            "SELECT count(*) FROM messages_fts WHERE messages_fts MATCH 'hello'"
        ).fetchone()[0] == 1

    def test_purge_is_idempotent(self):
        conn = _fixture_conn()
        assert len(_drop_fts_trigram_family(conn.cursor())) == 9
        # DROP ... IF EXISTS always succeeds, so a second call must report nothing removed.
        # Anything else means the caller logs a fake purge on every later store open.
        assert _drop_fts_trigram_family(conn.cursor()) == []
        assert _drop_fts_trigram_family(conn.cursor()) == []

    def test_an_already_absent_family_is_a_no_op(self):
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, content TEXT)")
        assert _drop_fts_trigram_family(conn.cursor()) == []


class TestStoreOpenHonoursTheOptOut:
    def test_opted_out_store_keeps_the_family_absent_across_opens(self, tmp_path, monkeypatch):
        db_path = tmp_path / "state.db"
        monkeypatch.setattr(_schema, "_fts_trigram_opted_out", lambda: True)

        holder = StoreHolder(db_path=db_path)
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                present = _objects(conn, "messages_fts_trigram%")
            finally:
                conn.close()
            assert present == []
        finally:
            holder.close()

        # A second open must not resurrect it.
        holder = StoreHolder(db_path=db_path)
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                assert _objects(conn, "messages_fts_trigram%") == []
                assert len(_objects(conn, "messages_fts%")) == 9
            finally:
                conn.close()
        finally:
            holder.close()

    def test_default_still_builds_the_family(self, tmp_path, monkeypatch):
        db_path = tmp_path / "state.db"
        monkeypatch.setattr(_schema, "_fts_trigram_opted_out", lambda: False)

        holder = StoreHolder(db_path=db_path)
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                assert len(_objects(conn, "messages_fts_trigram%")) == 9
            finally:
                conn.close()
        finally:
            holder.close()
