"""Activity timestamps on session.list, including exact-title lookups (#67122)."""

import pytest

import tui_gateway.server as srv
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def db(tmp_path, monkeypatch):
    store = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(srv, "_get_db", lambda: store)
    try:
        yield store
    finally:
        store.close()


def _list(**params):
    return srv._methods["session.list"](1, params)["result"]["sessions"]


def test_session_list_includes_last_active_reflecting_last_message(db):
    seed_session(db, "solo", "tui")
    seed_messages(db, "solo", {"role": "user", "content": "first", "timestamp": 1000.0},
                  {"role": "assistant", "content": "reply", "timestamp": 5000.5})

    row, = _list()
    assert row["last_active"] == 5000.5


@pytest.mark.parametrize("compressed", [False, True])
def test_session_list_last_active_falls_back_to_started_at(db, compressed):
    seed_session(db, "empty", "tui", title="Empty")
    if compressed:
        db.sessions.end("empty", "compression")
        seed_session(db, "tip", "tui", parent_session_id="empty")

    row, = _list()
    found, = _list(title="Empty")
    started = db.sessions.get("tip" if compressed else "empty").started_at
    assert found["last_active"] == row["last_active"] == started > 0


@pytest.mark.parametrize("compressed", [False, True])
def test_title_lookup_recency_equals_listing(db, compressed):
    seed_session(db, "root", "tui", title="Chat")
    seed_messages(db, "root", {"role": "user", "content": "first", "timestamp": 1000.0})
    tip = "root"
    if compressed:
        db.sessions.end("root", "compression")
        tip = "tip"
        seed_session(db, tip, "tui", parent_session_id="root")
    seed_messages(db, tip, {"role": "user", "content": "latest", "timestamp": 9000.0})

    found, = _list(title="Chat")
    listed, = _list()
    assert found["id"] == "root"
    assert found["resolved_id"] == listed["id"] == tip
    assert found["last_active"] == listed["last_active"] == 9000.0


def test_recency_matches_displayed_session_when_parent_is_newer(db):
    # A page can rank by a different segment. Both RPC paths must expose
    # the same timestamp as the displayed session, not a different session's.
    seed_session(db, "root", "tui", title="Chat")
    seed_messages(db, "root", {"role": "user", "content": "parent", "timestamp": 9000.0})
    db.sessions.end("root", "compression")
    seed_session(db, "tip", "tui", parent_session_id="root")
    seed_messages(db, "tip", {"role": "user", "content": "tip", "timestamp": 3000.0})
    seed_session(db, "other", "tui")
    seed_messages(db, "other", {"role": "user", "content": "other", "timestamp": 6000.0})

    listed = {row["id"]: row["last_active"] for row in _list()}
    found, = _list(title="Chat")
    assert listed == {"tip": 3000.0, "other": 6000.0}
    assert found["last_active"] == listed["tip"] == db.sessions.last_active("tip")
