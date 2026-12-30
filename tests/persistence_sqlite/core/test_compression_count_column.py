"""``sessions.compression_count`` (#146153): a store from the release before the column upgrades in place on the next
writable open (the column reads 0, nothing else moves) and round-trips a written count; a read-only open of a store
its gateway has not reconciled yet reads 0 instead of failing or reporting drift."""

from __future__ import annotations

import sqlite3
from contextlib import closing

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema_ddl import SCHEMA_VERSION
from persistence.sqlite.conversation._store.compression import (
    get_compression_count, get_compression_ineffective_count, set_compression_count, set_compression_ineffective_count,
)
from persistence.sqlite.conversation._store.messages import append_message, get_messages
from persistence.sqlite.conversation._store.sessions import create_session, get_session
from persistence_assembly import open_persistence, open_persistence_reader, open_store_admin, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.persistence_sqlite.conftest import profile_home


def _columns(path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return [row[1] for row in conn.execute("PRAGMA table_info(sessions)")]


def _downgrade_to_previous_release(path) -> None:
    """The store as the release before the column left it: no ``compression_count``, same schema version."""
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("ALTER TABLE sessions DROP COLUMN compression_count")
        conn.commit()
    assert "compression_count" not in _columns(path)


def test_previous_release_store_upgrades_in_place_and_round_trips(tmp_path):
    path = tmp_path / "state.db"
    holder = StoreHolder(path)
    create_session(holder, "old", "cli")
    append_message(holder, "old", role="user", content="retained")
    set_compression_ineffective_count(holder, "old", 2)
    holder.close()
    _downgrade_to_previous_release(path)

    holder = StoreHolder(path)
    try:
        # Additive: ADD COLUMN appends it with its default; no row, message or counter is lost.
        assert _columns(path)[-1] == "compression_count"
        assert get_compression_count(holder, "old") == 0
        assert get_session(holder, "old")["compression_count"] == 0
        assert get_compression_ineffective_count(holder, "old") == 2
        assert [m["content"] for m in get_messages(holder, "old")] == ["retained"]
        assert holder._conn.execute("SELECT version FROM schema_version").fetchone()[0] == SCHEMA_VERSION
        set_compression_count(holder, "old", 3)
        assert get_compression_count(holder, "old") == 3
        set_compression_count(holder, "old", -4)
        assert get_compression_count(holder, "old") == 0
        set_compression_count(holder, "old", 6)
    finally:
        holder.close()
    holder = StoreHolder(path)
    try:
        assert get_compression_count(holder, "old") == 6
    finally:
        holder.close()


def test_unreconciled_store_reads_zero_through_a_reader():
    home = profile_home("alpha")
    with open_persistence(profile_scope(home=home), eager=True) as store:
        seed_session(store, "s", "cli")
        store.lineage.set_compression_ineffective_count("s", 1)
    path = home / "state.db"
    _downgrade_to_previous_release(path)

    # A missing optional column is no drift: a reader of a store its gateway has not reconciled still opens.
    assert open_store_admin(path).schema_drift_reason() is None
    with open_persistence_reader(path, check_drift=True) as reader:
        reader.ready()
        assert reader.lineage.compression_count("s") == 0
        assert reader.lineage.compression_ineffective_count("s") == 1
        assert reader.sessions.get("s").compression_count == 0
    assert "compression_count" not in _columns(path)  # a reader never migrates

    with open_persistence(profile_scope(home=home), eager=True) as store:
        assert store.lineage.compression_count("s") == 0
        store.lineage.set_compression_count("s", 5)
    with open_persistence_reader(path, check_drift=True) as reader:
        assert reader.lineage.compression_count("s") == 5
        assert reader.sessions.get("s").compression_count == 5
