"""``turn_started_at`` on the stored session rows REST serves: pinned for the running turn, null otherwise."""

import time

import pytest
from starlette.testclient import TestClient

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

ROUTES = ("/api/sessions?limit=5", "/api/profiles/sessions?profile=default&limit=5", "/api/sessions/s")


@pytest.fixture
def clocks(_isolate_hermes_home):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    with open_persistence(profile_scope()) as store:
        seed_session(store, "s", "telegram")
        seed_messages(store, "s", {"role": "user", "content": "hi"})

    def read():
        seen = set()
        for route in ROUTES:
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
