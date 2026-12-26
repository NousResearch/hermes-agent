"""``turn_started_at`` on the stored session rows REST serves: pinned for the running turn, null otherwise."""

import time

import pytest
from starlette.testclient import TestClient

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

LISTINGS = ("/api/sessions?limit=5", "/api/sessions?limit=5&full=true", "/api/profiles/sessions?profile=default&limit=5")
ROUTES = (*LISTINGS, "/api/sessions/s", "/api/sessions/s/export")


@pytest.fixture
def clocks(_isolate_hermes_home):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    with open_persistence(profile_scope()) as store:
        seed_session(store, "s", "telegram")
        seed_messages(store, "s", {"role": "user", "content": "hi"})

    def read(routes=ROUTES):
        seen = set()
        for route in routes:
            body = client.get(route).json()
            [row] = body["sessions"] if "sessions" in body else [body]
            seen.add(row["turn_started_at"])
        return seen

    return read


def _stamp(at, started):
    with open_persistence(profile_scope()) as store:
        store.sessions.touch_activity("s", at, description="tool", turn_started_at=started)


def test_rows_time_the_running_turn(clocks):
    now = time.time()
    assert clocks() == {None}
    _stamp(now - 60, now - 100)
    assert clocks() == {now - 100}
    _stamp(now, now - 100)
    assert clocks() == {now - 100}
    with open_persistence(profile_scope()) as store:
        store.sessions.clear_activity_labels("s")
    assert clocks() == {None}
    _stamp(now + 1, now)
    assert clocks() == {now}
    with open_persistence(profile_scope()) as store:
        store.sessions.end("s", "done")
    assert clocks() == {None}


def test_a_turn_killed_without_cleanup_is_not_reported_running(clocks):
    from tests.fixtures.storage_holder import raw_holder

    long_ago = time.time() - 9000
    _stamp(long_ago, long_ago - 5)
    with open_persistence(profile_scope()) as store:
        raw_holder(store)._execute_write(lambda conn: conn.executescript(
            f"UPDATE sessions SET started_at = {long_ago}; UPDATE messages SET timestamp = {long_ago};") and None)
    assert clocks() == {None}


def test_a_rotated_conversation_lists_its_tips_clock(clocks):
    from persistence import SessionId
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession

    now = time.time()
    _stamp(now, now - 100)
    with open_persistence(profile_scope()) as store:
        store.lineage.publish_compression_child(
            SessionId("s"), NewSession(session_id=SessionId("tip"), source="telegram", parent_session_id=SessionId("s")),
            [NewMessage(role="user", content="summary")], require_compression_lease=False)
    assert clocks(LISTINGS) == {now - 100}
    with open_persistence(profile_scope()) as store:
        store.sessions.clear_activity_labels("tip")
    assert clocks(LISTINGS) == {None}


@pytest.mark.parametrize("idle, live", [(0, True), (9000, False)])
@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("source", ["telegram", "subagent"])
def test_an_export_changes_only_a_dead_turns_clock(clocks, monkeypatch, idle, live, hidden, source):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    now = time.time()
    with open_persistence(profile_scope()) as store:
        seed_session(store, "x", source)
        seed_messages(store, "x", {"role": "user", "content": "hi", "timestamp": now - 9500})
        store.sessions.update_tool_pin("x", {"version": 1, "tools": []})
        store.sessions.set_hidden("x", hidden)
        store.sessions.touch_activity("x", now - idle, description="tool", turn_started_at=now - 9100)
        stored = store.sessions.get("x").as_session_row()
    exported = TestClient(app).get("/api/sessions/x/export", headers={_SESSION_HEADER_NAME: _SESSION_TOKEN}).json()
    assert [message["content"] for message in exported.pop("messages")] == ["hi"]
    assert exported == {**stored, "turn_started_at": now - 9100 if live else None}
