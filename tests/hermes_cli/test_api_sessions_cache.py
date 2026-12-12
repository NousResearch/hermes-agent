"""``/api/sessions`` response cache — single-profile twin of the fan-out cache (8919
machinery, 8915 v3 deltas-gate invalidation). Same contract: repeat poll opens
nothing; a membership commit (its tombstone) invalidates IMMEDIATELY, inside the
racy mtime window; a message storm never invalidates anything; audit drift (no
tombstone) is bounded by the backstop TTL; errors never cached; TTL 0 disables.
The wall-clock ``is_active`` stamp is restamped on every response from the cached
row fields, so the long backstop window cannot freeze an active dot.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli.web_routers import sessions as sessions_routes
from tui_gateway import session_list_cache as slc


@pytest.fixture(autouse=True)
def _fresh_caches():
    slc.reset()
    yield
    slc.reset()


@pytest.fixture
def home(_isolate_hermes_home):
    from hermes_constants import get_hermes_home

    root = get_hermes_home()
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    return root


@pytest.fixture
def client(home):
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


@pytest.fixture
def open_counts(monkeypatch):
    counts = {"n": 0}
    real = sessions_routes._open_session_db_for_profile

    def counting_open(profile, *args, **kwargs):
        counts["n"] += 1
        return real(profile, *args, **kwargs)

    monkeypatch.setattr(sessions_routes, "_open_session_db_for_profile", counting_open)
    return counts


def _seed(home: Path, session_id: str) -> None:
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, session_id, "cli")
        seed_messages(db, session_id, {"role": "user", "content": "hi"})


def _expire_entries() -> None:
    for cache in (slc.PROJECTS_TREE, slc.PROFILES_SESSIONS, slc.PROFILES_SESSION_ROWS,
                  slc.API_SESSIONS):
        for key, (sig, payload, at) in list(cache._entries.items()):
            cache._entries[key] = (sig, payload, at - (slc._CACHE_TTL_SECONDS + 0.1))


def _ids(payload) -> set:
    return {row["id"] for row in payload["sessions"]}


def test_repeated_poll_opens_no_store(client, home, open_counts):
    _seed(home, "chat-1")
    first = client.get("/api/sessions").json()
    assert open_counts["n"] == 1
    second = client.get("/api/sessions").json()
    assert second == first
    assert open_counts["n"] == 1
    assert "chat-1" in _ids(first)


def test_new_session_picked_up_next_poll(client, home, open_counts):
    _seed(home, "chat-1")
    assert "chat-1" in _ids(client.get("/api/sessions").json())

    _seed(home, "chat-2")
    # 8915 v3: the create's commit wrote a tombstone; the gate — not state.db's stat
    # — invalidates. Even inside the racy mtime window the NEXT poll rebuilds.
    # Under SWR this is the PROVEN-change leg: a settled gate mismatch recomputes
    # synchronously at ANY age, so the crossing machinery never gates a tapped write.
    fresh = client.get("/api/sessions").json()
    assert {"chat-1", "chat-2"} <= _ids(fresh)
    assert open_counts["n"] == 2


def test_lost_tombstone_picked_up_at_ttl_crossing(client, home, open_counts, monkeypatch):
    """The ONLY staleness class left: a write whose site forgot its tap (audit drift).
    The gate cannot see it; the backstop TTL bounds it — TTL plus one background
    refresh (unconditionally capped at 2 x TTL), the t_2e52e27b SWR shape."""
    monkeypatch.setattr(slc, "_spawn_refresh", lambda fn: fn())  # deterministic leg
    _seed(home, "chat-1")
    assert "chat-1" in _ids(client.get("/api/sessions").json())

    import sqlite3
    raw = sqlite3.connect(home / "state.db")   # a writer that declared nothing
    raw.execute("INSERT INTO sessions (id, source, started_at, message_count) "
                "VALUES ('drifted', 'cli', 1, 0)")
    raw.commit()
    raw.close()
    stale = client.get("/api/sessions").json()  # gate blind by design: cached serve
    assert "drifted" not in _ids(stale)
    assert open_counts["n"] == 1

    _expire_entries()
    crossing = client.get("/api/sessions").json()
    # Contract (t_2e52e27b, folded onto the gate): the crossing serves the previous
    # answer — the gate is settled-equal, nothing is PROVEN changed — and the re-read
    # lands on the background leg (inline stand-in), off the response path.
    assert "drifted" not in _ids(crossing)
    assert open_counts["n"] == 2  # the leg re-read (inline stand-in)
    fresh = client.get("/api/sessions").json()
    assert "drifted" in _ids(fresh)
    assert open_counts["n"] == 2


def test_distinct_params_get_distinct_entries(client, home, open_counts):
    _seed(home, "chat-1")
    client.get("/api/sessions", params={"limit": 1}).json()
    client.get("/api/sessions", params={"limit": 2}).json()
    assert open_counts["n"] == 2
    assert len(slc.API_SESSIONS._entries) == 2


def test_error_response_not_cached(client, home, open_counts):
    _seed(home, "chat-1")
    # Validation failures raise before any read; nothing lands in the cache.
    bad = client.get("/api/sessions", params={"archived": "sideways"})
    assert bad.status_code == 400
    assert not slc.API_SESSIONS._entries
    ok = client.get("/api/sessions")
    assert ok.status_code == 200
    assert "chat-1" in _ids(ok.json())
    assert open_counts["n"] == 1


def test_kill_switch(client, home, open_counts, monkeypatch):
    monkeypatch.setattr(slc, "_CACHE_TTL_SECONDS", 0.0)
    _seed(home, "chat-1")
    client.get("/api/sessions").json()
    client.get("/api/sessions").json()
    assert open_counts["n"] == 2
    assert not slc.API_SESSIONS._entries
