"""A request without cursor parameters is answered by the offset path alone, with its old body and headers."""

import hashlib

import pytest
from starlette.testclient import TestClient

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def client(_isolate_hermes_home, monkeypatch):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from persistence.sqlite.conversation.sessions import SQLiteSessionRepository

    def refuse(*_a, **_k):
        raise AssertionError("the offset path reached cursor paging")
    for verb in ("list_sessions_page", "session_change_mark", "session_list_changes"):
        monkeypatch.setattr(SQLiteSessionRepository, verb, refuse, raising=False)
    with open_persistence(profile_scope()) as store:
        for i in range(4):
            seed_session(store, f"c{i}", "cli", pinned=i == 0 or None)
            seed_messages(store, f"c{i}", {"role": "user", "content": "hi"})
    http = TestClient(app)
    http.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return http


@pytest.mark.parametrize("path,keys", [
    ("/api/sessions?limit=2&offset=1&order=recent", ["sessions", "total", "limit", "offset", "storage"]),
    ("/api/profiles/sessions?limit=2", ["sessions", "total", "profile_totals", "limit", "offset", "errors", "storage"]),
    ("/api/profiles/sessions/sidebar?recents_limit=2", ["recents", "cron", "messaging", "errors", "storage"]),
])
def test_old_clients_get_the_old_reply(client, path, keys):
    reply = client.get(path)
    assert reply.status_code == 200 and list(reply.json()) == keys
    body = reply.json()
    for part in ("recents", "cron", "messaging"):
        assert "next_cursor" not in body.get(part, {})
    assert reply.headers["etag"].replace("-gzip", "") == f'"{hashlib.sha256(reply.content).hexdigest()}"'
    assert reply.headers["cache-control"] == "no-cache"
    again = client.get(path, headers={"If-None-Match": reply.headers["etag"]})
    assert again.status_code == 304 and again.content == b""
