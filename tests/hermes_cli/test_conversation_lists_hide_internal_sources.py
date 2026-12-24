"""Conversation lists leave one-shot, kanban and tool runs out unless the caller asks (#172287)."""

import pytest
from starlette.testclient import TestClient

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

_ROWS = {"chat-a": "cli", "run-1": "oneshot", "kb-1": "kanban", "tool-1": "tool", "cron-1": "cron"}


@pytest.mark.parametrize("path", ["/api/sessions", "/api/profiles/sessions"])
def test_internal_runs_are_listed_only_when_asked_for(path, _isolate_hermes_home):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    with open_persistence(profile_scope()) as store:
        for sid, source in _ROWS.items():
            seed_session(store, sid, source, title=f"{sid} title")
            seed_messages(store, sid, {"role": "user", "content": "hi"})
        seed_session(store, "old-run", "oneshot", archived=True)

    def ids(query):
        body = client.get(f"{path}?profile=default&limit=50{query}").json()
        assert body["total"] == len(body["sessions"])  # hidden rows never leave a short page
        return {row["id"] for row in body["sessions"]}

    assert ids("") == {"chat-a", "cron-1"}
    # The mobile apps' own list: kanban rows feed their "Kanban workers" filter.
    assert ids("&exclude_sources=oneshot,subagent") == {"chat-a", "cron-1", "kb-1"}
    assert ids("&source=oneshot") == {"run-1"}
    assert ids("&sources=tool,cli") == {"tool-1", "chat-a"}
    assert ids("&include_internal=1") == set(_ROWS)
    assert ids("&archived=only") == {"old-run"}  # still restorable
    if path == "/api/profiles/sessions":
        assert ids("&search=run-1") == {"run-1"}
