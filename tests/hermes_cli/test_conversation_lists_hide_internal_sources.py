"""Conversation lists leave internal runs out unless a caller names one (#151820, #172287).

One-shot, kanban and tool runs are executions, not conversations — and a one-shot carries no
title — so the web listing endpoints hide them the way the pickers and ``session.list`` already
do. The desktop session picker / command palette and the mobile app read
``/api/profiles/sessions`` with no source filter and showed those rows as Untitled.
"""

from starlette.testclient import TestClient

_ROWS = {"chat-a": "cli", "run-1": "oneshot", "kb-1": "kanban", "tool-1": "tool", "cron-1": "cron"}
_INTERNAL = {"run-1", "kb-1", "tool-1"}


def _seed(store):
    from tests.fixtures.storage_seed import seed_messages, seed_session

    for sid, source in _ROWS.items():
        seed_session(store, sid, source)
        seed_messages(store, sid, {"role": "user", "content": "hi"})


def _client():
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client


def _ids(client, path, query=""):
    response = client.get(f"{path}?profile=default&limit=50&min_messages=1&archived=exclude{query}")
    assert response.status_code == 200, response.text
    body = response.json()
    ids = {row["id"] for row in body["sessions"]}
    assert body["total"] == len(ids)
    return ids


def test_profiles_sessions_hide_internal_runs_unless_named_or_opted_in(_isolate_hermes_home):
    from persistence_assembly import open_persistence, profile_scope

    client = _client()
    with open_persistence(profile_scope()) as store:
        _seed(store)

    path = "/api/profiles/sessions"
    assert _ids(client, path) == {"chat-a", "cron-1"}
    # A caller that excludes another source still gets no internal runs.
    assert _ids(client, path, "&exclude_sources=cron") == {"chat-a"}
    # Naming a source is an explicit ask, so it is honoured.
    assert _ids(client, path, "&source=oneshot") == {"run-1"}
    assert _ids(client, path, "&sources=oneshot,cli") == {"run-1", "chat-a"}
    # include_internal=1 asks for every source.
    assert _ids(client, path, "&include_internal=1") == set(_ROWS)
    assert _ids(client, path, "&include_internal=1&exclude_sources=cron") == set(_ROWS) - {"cron-1"}

    # The default exclusion runs before LIMIT/OFFSET, so totals and pages agree.
    pages = [client.get(f"{path}?profile=default&limit=1&offset={offset}&min_messages=1&archived=exclude").json()
             for offset in range(2)]
    assert [page["total"] for page in pages] == [2, 2]
    assert {row["id"] for page in pages for row in page["sessions"]} == {"chat-a", "cron-1"}


def test_sessions_list_hides_internal_runs_unless_named_or_opted_in(_isolate_hermes_home):
    from persistence_assembly import open_persistence, profile_scope

    client = _client()
    with open_persistence(profile_scope()) as store:
        _seed(store)

    path = "/api/sessions"
    assert _ids(client, path) == {"chat-a", "cron-1"}
    assert _ids(client, path, "&exclude_sources=cron") == {"chat-a"}
    assert _ids(client, path, "&source=oneshot") == {"run-1"}
    assert _ids(client, path, "&include_internal=1") == set(_ROWS)


def test_sidebar_recents_and_messaging_hide_internal_runs(_isolate_hermes_home):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    client = _client()
    with open_persistence(profile_scope()) as store:
        _seed(store)
        seed_session(store, "tg-1", "telegram")
        seed_messages(store, "tg-1", {"role": "user", "content": "hi"})

    def sidebar(query=""):
        response = client.get(f"/api/profiles/sessions/sidebar?recents_profile=default{query}")
        assert response.status_code == 200, response.text
        return response.json()

    default = sidebar()
    assert {row["id"] for row in default["recents"]["sessions"]} == {"chat-a", "cron-1", "tg-1"}
    assert default["recents"]["profiles_usage"]["default"]["sessions"] == 3

    scoped = sidebar("&recents_exclude=cron")
    assert {row["id"] for row in scoped["recents"]["sessions"]} == {"chat-a", "tg-1"}
    assert scoped["recents"]["profiles_usage"]["default"]["sessions"] == 2

    # The messaging slice's own client sends its local-source excludes; internal runs stay out
    # even when that list does not name them.
    messaging = sidebar("&messaging_exclude=cli,cron")
    assert {row["id"] for row in messaging["messaging"]["sessions"]} == {"tg-1"}
    assert messaging["messaging"]["total"] == 1


def test_show_subagents_keeps_delegate_runs_with_internal_sources_hidden(_isolate_hermes_home):
    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    (get_hermes_home() / "config.yaml").write_text("sessions:\n  show_subagents: true\n", encoding="utf-8")
    client = _client()
    with open_persistence(profile_scope()) as store:
        seed_session(store, "chat-a", "cli")
        seed_messages(store, "chat-a", {"role": "user", "content": "hi"})
        seed_session(store, "delegate-run", "subagent", parent_session_id="chat-a",
                     model_config={"_delegate_from": "chat-a"})
        seed_messages(store, "delegate-run", {"role": "user", "content": "hi"})
        seed_session(store, "run-1", "oneshot")
        seed_messages(store, "run-1", {"role": "user", "content": "hi"})

    for path in ("/api/profiles/sessions", "/api/sessions"):
        assert _ids(client, path) == {"chat-a", "delegate-run"}

    sidebar = client.get("/api/profiles/sessions/sidebar?recents_profile=default").json()
    assert {row["id"] for row in sidebar["recents"]["sessions"]} == {"chat-a", "delegate-run"}
    assert sidebar["recents"]["profiles_usage"]["default"]["sessions"] == 2
