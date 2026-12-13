"""Compact trigram exclusion for Kanban transcripts (#158882)."""

from contextlib import contextmanager

import pytest

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema_ddl import FTS_STALE_KEY, FTS_TRIGRAM_SQL, SCHEMA_VERSION
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session


def _trigram_hits(store, term):
    return {row[0] for row in store._conn.execute(
        "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH ?", (term,)
    )}


def _append(store, source, text):
    create_session(store, source, source=source)
    return append_message(store, source, role="assistant", content=text)


def test_kanban_writes_stay_in_word_search_only(tmp_path):
    with StoreHolder(db_path=tmp_path / "state.db") as store:
        if not store._trigram_available:
            pytest.skip("SQLite trigram tokenizer unavailable")
        worker = _append(store, "kanban", "release appliance")
        human = _append(store, "cli", "release appliance")
        assert _trigram_hits(store, "pliance") == {human}
        assert {row["session_id"] for row in search_messages(store, "release")} == {"kanban", "cli"}

        store._conn.execute("UPDATE messages SET content='edited submarine' WHERE id IN (?, ?)", (worker, human))
        assert _trigram_hits(store, "marine") == {human}
        assert _trigram_hits(store, "pliance") == set()
        assert {row["session_id"] for row in search_messages(store, "edited")} == {"kanban", "cli"}
        store._conn.execute("DELETE FROM messages WHERE id IN (?, ?)", (worker, human))
        assert _trigram_hits(store, "marine") == set()
        assert search_messages(store, "edited") == []


def _create_v35_index(path):
    with StoreHolder(db_path=path) as store:
        if not store._trigram_available:
            pytest.skip("SQLite trigram tokenizer unavailable")
        for action in ("insert", "update", "delete"):
            store._conn.execute(f"DROP TRIGGER messages_fts_trigram_{action}")
        store._conn.execute("DROP VIEW messages_fts_trigram_src")
        store._conn.executescript(FTS_TRIGRAM_SQL.replace(", 'kanban'", ""))
        store._conn.execute("UPDATE schema_version SET version = 35")
        worker = _append(store, "kanban", "milestone rainwater")
        human = _append(store, "cli", "milestone rainwater")
        assert _trigram_hits(store, "water") == {worker, human}
        return worker, human


def test_v35_compact_index_drops_historical_kanban_postings_on_reopen(tmp_path):
    path = tmp_path / "state.db"
    _, human = _create_v35_index(path)

    with StoreHolder(db_path=path) as store:
        assert _trigram_hits(store, "water") == {human}
        assert {row["session_id"] for row in search_messages(store, "milestone")} == {"kanban", "cli"}
        assert store._conn.execute("SELECT version FROM schema_version").fetchone()[0] == SCHEMA_VERSION
        worker_new = append_message(store, "kanban", role="user", content="postupgrade saucepan")
        assert _trigram_hits(store, "sauce") == set()
        assert [row["id"] for row in search_messages(store, "postupgrade")] == [worker_new]


def test_v35_exclusion_retries_when_rebuild_admission_is_unavailable(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    _, human = _create_v35_index(path)
    stale_query = "SELECT value FROM state_meta WHERE key = ?"

    @contextmanager
    def deny_rebuild(*args, **kwargs):
        yield False

    with monkeypatch.context() as patch:
        patch.setattr(_schema, "fts_rebuild_admission", deny_rebuild)
        with StoreHolder(db_path=path) as store:
            # Native admission deferral detaches FTS and leaves a durable recovery marker.
            assert [row[0] for row in store._conn.execute(stale_query, (FTS_STALE_KEY,))] == ["1"]
            added = append_message(store, "kanban", role="user", content="deferred saucepan")
            row = store._conn.execute("SELECT content FROM messages WHERE id = ?", (added,)).fetchone()
            assert row[0] == "deferred saucepan"

    with StoreHolder(db_path=path) as store:
        assert store._conn.execute(stale_query, (FTS_STALE_KEY,)).fetchone() is None
        assert _trigram_hits(store, "water") == {human}
        assert _trigram_hits(store, "sauce") == set()
        assert [row["id"] for row in search_messages(store, "deferred")] == [added]
        assert store._conn.execute("SELECT version FROM schema_version").fetchone()[0] == SCHEMA_VERSION
