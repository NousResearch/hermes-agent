"""Stored fork markers on SQLite remain available beside the typed projection."""

import json
import sqlite3

from persistence.conversation.sessions import NewSession, ReplaceSessionConfig
from tests.persistence_sqlite.conftest import store_for


def test_marker_listing_finishes_without_a_pooled_reader(backend, scope_a):
    """Read-only holders use the writer lock for both the page and the snapshot check."""
    import threading

    from persistence.conversation.sessions import MarkerListingQuery
    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite.conversation._store.model_config import marker_listing

    backend.open(scope_a).sessions.create(NewSession("filed", "cron", model_config={"inbox": {"at": 1}}))
    result = {}

    def read():
        holder = StoreHolder(store_for(scope_a), read_only=True)
        try:
            result.update(marker_listing(holder, MarkerListingQuery("inbox", "at", "continued", "review", 10)))
        finally:
            holder.close()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(timeout=10)
    assert not reader.is_alive(), "snapshot check reacquired the unpooled reader's lock"
    assert result["total"] == 1 and result["rows"][0]["session_id"] == "filed"


def test_marker_listing_reads_once_while_another_connection_writes(backend, scope_a, monkeypatch):
    """Without a pooled reader a write from another connection during the scan must not make the
    listing read again: page and counts share one read transaction, so the first pass is consistent."""
    from persistence.conversation.sessions import MarkerListingQuery
    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite.conversation._store import model_config

    backend.open(scope_a).sessions.create(NewSession("filed", "cron", model_config={"inbox": {"at": 1}}))
    page_sql, scans = model_config.marker_page_sql, []

    def page_while_written(query):
        scans.append(query)
        if len(scans) > 20:
            raise AssertionError("marker_listing kept re-reading")
        with sqlite3.connect(store_for(scope_a)) as other:
            other.execute("UPDATE sessions SET title = ? WHERE id = 'filed'", (f"edit {len(scans)}",))
        return page_sql(query)

    monkeypatch.setattr(model_config, "marker_page_sql", page_while_written)
    holder = StoreHolder(store_for(scope_a), read_only=True)
    try:
        result = model_config.marker_listing(holder, MarkerListingQuery("inbox", "at", "continued", "review", 10))
    finally:
        holder.close()
    assert len(scans) == 1
    assert result["total"] == 1 and result["rows"][0]["session_id"] == "filed"


def _stored_config(scope, session_id):
    with sqlite3.connect(store_for(scope)) as connection:
        return connection.execute("SELECT model_config FROM sessions WHERE id = ?", (session_id,)).fetchone()[0]


def test_create_and_read_preserve_every_lineage_marker(backend, scope_a):
    config = {"before": 1, "_branched_from": " branch ", "_reset_from": " reset ", "after": 2}
    sessions = backend.open(scope_a).sessions
    sessions.create(NewSession("parent", "cli"))
    sessions.create(NewSession("child", "cli", parent_session_id="parent", model_config=config))
    assert json.loads(_stored_config(scope_a, "child")) == config
    record = sessions.get("child")
    assert dict(record.model_config) == config
    assert record.lineage_origin_id == " branch "
    assert sessions.get_model_config_value("child", "_branched_from") == " branch "
    sessions.replace_session_config("child", ReplaceSessionConfig(model_config=config))
    assert _stored_config(scope_a, "child") == json.dumps(config)
