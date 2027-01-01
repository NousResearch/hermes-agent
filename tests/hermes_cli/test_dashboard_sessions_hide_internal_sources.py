"""The dashboard session list and search hide internal sources (kanban, tool, oneshot) on a bare request.

One-shot runs (``hermes -m pro -z`` reviewers) used to land in the dashboard chat sidebar because
``GET /api/sessions`` applied no default source filter; every picker already hides
``INTERNAL_LISTING_SOURCES``. A request that names a source scope keeps its own shape.
"""

from starlette.testclient import TestClient


def _client():
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client


def _seed():
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    with open_persistence(profile_scope()) as store:
        seed_session(store, "ui", "tui", title="UI chat")
        seed_messages(store, "ui", {"role": "user", "content": "hello"})
        seed_session(store, "rev", "oneshot")
        seed_messages(store, "rev", {"role": "user", "content": "Kamu reviewer model pro. Review plan di /tmp/x.md"})
        seed_session(store, "kb", "kanban", title="Kanban card")
        seed_messages(store, "kb", {"role": "user", "content": "card"})
        seed_session(store, "tl", "tool", title="Tool run")
        seed_messages(store, "tl", {"role": "user", "content": "tool"})
        seed_session(store, "sub", "subagent", parent_session_id="ui", model_config={"_delegate_from": "ui"})
        seed_messages(store, "sub", {"role": "user", "content": "delegate"})


def _page(client, **params):
    query = {"profile": "default", "limit": 50, "order": "recent", "min_messages": 0, **params}
    response = client.get("/api/sessions", params=query)
    assert response.status_code == 200
    body = response.json()
    return {row["id"] for row in body["sessions"]}, body["total"]


def test_bare_listing_hides_internal_sources_and_named_scopes_are_honoured(_isolate_hermes_home):
    client = _client()
    _seed()

    assert _page(client) == ({"ui"}, 1)
    assert _page(client, source="oneshot") == ({"rev"}, 1)
    assert _page(client, sources="oneshot,tool") == ({"rev", "tl"}, 2)
    assert _page(client, exclude_sources="tui") == ({"kb", "rev", "tl"}, 3)
    # Empty source params are bare, not a scope.
    assert _page(client, source="", sources="", exclude_sources="") == ({"ui"}, 1)


def test_pinned_oneshot_row_stays_hidden_on_a_bare_listing(_isolate_hermes_home):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    client = _client()
    _seed()
    with open_persistence(profile_scope()) as store:
        seed_session(store, "pin", "oneshot", pinned=True)
        seed_messages(store, "pin", {"role": "user", "content": "pinned reviewer"})

    assert _page(client) == ({"ui"}, 1)
    assert _page(client, source="oneshot") == ({"pin", "rev"}, 2)


def test_show_subagents_widens_a_bare_listing_without_re_admitting_internal_sources(_isolate_hermes_home):
    from hermes_constants import get_hermes_home

    client = _client()
    _seed()
    (get_hermes_home() / "config.yaml").write_text("sessions:\n  show_subagents: true\n")

    assert _page(client) == ({"ui", "sub"}, 2)
    # A caller scoping the list with exclude_sources keeps its own shape (subagent stripped, no default added).
    assert _page(client, exclude_sources="subagent") == ({"ui", "kb", "rev", "tl", "sub"}, 5)


def test_search_hides_internal_sources_on_a_bare_query_unless_named(_isolate_hermes_home):
    client = _client()
    _seed()

    def hit_ids(**params):
        response = client.get("/api/sessions/search", params={"q": "reviewer", "limit": 20, **params})
        assert response.status_code == 200
        return {hit["id"] for hit in response.json()["results"]}

    assert hit_ids() == set()
    assert hit_ids(source="oneshot") == {"rev"}
