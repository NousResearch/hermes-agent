"""``session.list`` rows expose the shared read state (hermes-agent#171466).

The store listing and REST ``/api/sessions`` already carry ``unread`` and the durable
``last_read_at`` watermark; the RPC row summary dropped both. Cover the bulk listing
and the exact-title lookup (including a compression lineage tip).
"""

import time

import pytest

import tui_gateway.methods_session
import tui_gateway.server as srv
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(srv, "_get_db", lambda: database)
    try:
        yield database
    finally:
        database.close()


def _call(method: str, params: dict) -> dict:
    return srv._methods[method](1, params)


def _only_row(sid: str) -> dict:
    rows = _call("session.list", {})["result"]["sessions"]
    assert [row["id"] for row in rows] == [sid]
    return rows[0]


def test_session_list_row_carries_unread_and_last_read_at(db):
    seed_session(db, "s1", "cli", title="Tracked")
    seed_messages(db, "s1", {"role": "user", "content": "hi"})

    # Never-tracked rows are read with no watermark.
    row = _only_row("s1")
    assert row["unread"] is False
    assert row["last_read_at"] is None

    # Explicit unread stamp (0.0) marks the row unread.
    assert db.sessions.set_read("s1", read=False) is True
    row = _only_row("s1")
    assert row["unread"] is True
    assert row["last_read_at"] == 0.0

    # Marking read stamps a positive watermark and clears the flag.
    assert db.sessions.set_read("s1", read=True) is True
    row = _only_row("s1")
    assert row["unread"] is False
    assert row["last_read_at"] > 0

    # New activity after the watermark flips unread without touching last_read_at.
    watermark = row["last_read_at"]
    seed_messages(db, "s1", {"role": "assistant", "content": "reply", "timestamp": watermark + 1})
    row = _only_row("s1")
    assert row["unread"] is True
    assert row["last_read_at"] == watermark


def test_session_list_title_lookup_carries_read_state_matching_bulk_listing(db):
    t0 = time.time() - 3600
    holder = raw_holder(db)
    seed_session(db, "root1", "cli", title="Tracked")
    holder._execute_write(lambda conn: conn.execute("UPDATE sessions SET started_at=? WHERE id=?", (t0, "root1")))
    seed_messages(db, "root1", {"role": "user", "content": "pre-compression"})
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET ended_at=?, end_reason=? WHERE id=?", (t0 + 1800, "compression", "root1"),
    ))
    seed_session(db, "tip1", "cli", parent_session_id="root1")
    seed_messages(db, "tip1", {"role": "user", "content": "continuing"})

    def title_row() -> dict:
        rows = _call("session.list", {"title": "Tracked"})["result"]["sessions"]
        assert [row["id"] for row in rows] == ["root1"]
        return rows[0]

    # Untracked lineage: the title lookup reports the same read state as the listing.
    row = title_row()
    assert row["resolved_id"] == "tip1"
    assert row["unread"] is False
    assert row["last_read_at"] is None

    # Reading the lineage stamps the shared watermark on root and tip.
    assert db.sessions.set_read("root1", read=True) is True
    row = title_row()
    bulk = _only_row("tip1")
    assert row["unread"] is False
    assert bulk["unread"] is False
    assert row["last_read_at"] == bulk["last_read_at"] > 0

    # New tip activity postdates the watermark: both paths flip unread together.
    seed_messages(db, "tip1", {"role": "assistant", "content": "new reply", "timestamp": row["last_read_at"] + 1})
    row = title_row()
    bulk = _only_row("tip1")
    assert row["unread"] is True
    assert bulk["unread"] is True
    assert row["last_read_at"] == bulk["last_read_at"]
