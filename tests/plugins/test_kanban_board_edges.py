"""Behaviour: ``GET /api/plugins/kanban/board`` exposes a root ``edges`` list.

Each edge is ``{"parent": <id>, "child": <id>}`` for a ``task_links`` row whose
both endpoints are on the returned board (so the archive and tenant filters
hide the edge together with the card). ``link_counts`` keeps counting every
link, archived or not. Fixtures are copied from
``test_kanban_dashboard_plugin.py`` (no shared conftest exists for them).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb

BOARD = "/api/plugins/kanban/board"


def _load_plugin_router():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    assert plugin_file.exists(), f"plugin file missing: {plugin_file}"
    spec = importlib.util.spec_from_file_location(
        "hermes_dashboard_plugin_kanban_board_edges_test", plugin_file,
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.router


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def client(kanban_home):
    app = FastAPI()
    app.include_router(_load_plugin_router(), prefix="/api/plugins/kanban")
    return TestClient(app)


def _create(client, title, **extra):
    r = client.post("/api/plugins/kanban/tasks", json={"title": title, **extra})
    assert r.status_code == 200, r.text
    return r.json()["task"]["id"]


def _board(client, query=""):
    r = client.get(f"{BOARD}{query}")
    assert r.status_code == 200, r.text
    return r.json()


def _cards(data):
    """Map title -> card across every column of a board payload."""
    return {t["title"]: t for col in data["columns"] for t in col["tasks"]}


# ---------------------------------------------------------------------------
# 1. One link between two visible tasks is one edge
# ---------------------------------------------------------------------------

def test_board_lists_the_single_link_as_an_edge(client):
    a = _create(client, "A")
    b = _create(client, "B", parents=[a])

    data = _board(client)

    assert "edges" in data, f"GET /board must expose a root 'edges' key: {sorted(data)}"
    assert data["edges"] == [{"parent": a, "child": b}], (
        f"expected exactly the edge A->B, got {data['edges']!r}"
    )


# ---------------------------------------------------------------------------
# 2. Tasks without links give an empty edge list
# ---------------------------------------------------------------------------

def test_board_without_links_has_empty_edges(client):
    _create(client, "A")
    _create(client, "B")

    data = _board(client)

    assert "edges" in data, f"GET /board must expose a root 'edges' key: {sorted(data)}"
    assert data["edges"] == [], f"no link was created, edges must be empty: {data['edges']!r}"


# ---------------------------------------------------------------------------
# 3. Archived child: edge hidden, link_counts still counts the link
# ---------------------------------------------------------------------------

def test_archived_endpoint_hides_edge_but_link_counts_keep_the_link(client):
    a = _create(client, "A")
    b = _create(client, "B", parents=[a])
    before = _cards(_board(client))["A"]["link_counts"]
    assert before == {"parents": 0, "children": 1}, f"precondition: {before!r}"

    r = client.post("/api/plugins/kanban/tasks/bulk", json={"ids": [b], "archive": True})
    assert r.status_code == 200, r.text
    assert all(res["ok"] for res in r.json()["results"]), f"archive refused: {r.json()!r}"

    data = _board(client)
    assert "edges" in data, f"GET /board must expose a root 'edges' key: {sorted(data)}"
    assert data["edges"] == [], (
        f"an edge whose child is archived must not be listed without include_archived: {data['edges']!r}"
    )
    after = _cards(data)["A"]["link_counts"]
    assert after == {"parents": 0, "children": 1}, (
        f"link_counts must keep counting archived links, got {after!r}"
    )


# ---------------------------------------------------------------------------
# 4. Same situation with include_archived=true: edge is listed again
# ---------------------------------------------------------------------------

def test_include_archived_lists_the_edge_to_archived_child(client):
    a = _create(client, "A")
    b = _create(client, "B", parents=[a])
    r = client.post("/api/plugins/kanban/tasks/bulk", json={"ids": [b], "archive": True})
    assert r.status_code == 200, r.text
    assert all(res["ok"] for res in r.json()["results"]), f"archive refused: {r.json()!r}"

    data = _board(client, "?include_archived=true")

    assert "edges" in data, f"GET /board must expose a root 'edges' key: {sorted(data)}"
    assert data["edges"] == [{"parent": a, "child": b}], (
        f"with include_archived=true the archived child's edge must be listed: {data['edges']!r}"
    )


# ---------------------------------------------------------------------------
# 5. Tenant filter hides an edge whose child is in another tenant
# ---------------------------------------------------------------------------

def test_tenant_filter_hides_cross_tenant_edge(client):
    a = _create(client, "A", tenant="X")
    _create(client, "B", tenant="Y", parents=[a])

    data = _board(client, "?tenant=X")

    assert "A" in _cards(data), "precondition: tenant X board must show card A"
    assert "B" not in _cards(data), "precondition: tenant X board must hide card B"
    assert "edges" in data, f"GET /board must expose a root 'edges' key: {sorted(data)}"
    assert data["edges"] == [], (
        f"the A->B edge must not leak into the tenant X board: {data['edges']!r}"
    )


# ---------------------------------------------------------------------------
# 6. Several edges are sorted by (parent, child) and none is lost
# ---------------------------------------------------------------------------

def test_edges_are_sorted_by_parent_then_child(client):
    a = _create(client, "A")
    b = _create(client, "B")
    c = _create(client, "C")
    for parent, child in ((a, c), (b, c), (a, b)):
        r = client.post("/api/plugins/kanban/links", json={"parent_id": parent, "child_id": child})
        assert r.status_code == 200, r.text

    data = _board(client)

    expected = sorted(
        [{"parent": a, "child": c}, {"parent": b, "child": c}, {"parent": a, "child": b}],
        key=lambda e: (e["parent"], e["child"]),
    )
    assert "edges" in data, f"GET /board must expose a root 'edges' key: {sorted(data)}"
    assert len(data["edges"]) == 3, f"expected 3 edges, got {data['edges']!r}"
    assert data["edges"] == expected, f"edges must be sorted by (parent, child): {data['edges']!r}"


# ---------------------------------------------------------------------------
# 7. Non-regression: existing keys and per-card counters are unchanged
# ---------------------------------------------------------------------------

def test_existing_board_keys_and_counters_are_unchanged(client):
    a = _create(client, "A")
    b = _create(client, "B")
    c = _create(client, "C")
    for parent, child in ((a, c), (b, c), (a, b)):
        r = client.post("/api/plugins/kanban/links", json={"parent_id": parent, "child_id": child})
        assert r.status_code == 200, r.text

    data = _board(client)

    for key in ("columns", "tenants", "assignees", "latest_event_id", "now"):
        assert key in data, f"root key {key!r} must stay on GET /board: {sorted(data)}"
    cards = _cards(data)
    assert cards["A"]["link_counts"] == {"parents": 0, "children": 2}, (
        f"A link_counts changed: {cards['A']['link_counts']!r}"
    )
    assert cards["B"]["link_counts"] == {"parents": 1, "children": 1}, (
        f"B link_counts changed: {cards['B']['link_counts']!r}"
    )
    assert cards["C"]["link_counts"] == {"parents": 2, "children": 0}, (
        f"C link_counts changed: {cards['C']['link_counts']!r}"
    )
    assert cards["A"]["progress"] == {"done": 0, "total": 2}, f"A progress changed: {cards['A']['progress']!r}"
    assert cards["B"]["progress"] == {"done": 0, "total": 1}, f"B progress changed: {cards['B']['progress']!r}"
    assert cards["C"]["progress"] is None, f"C has no children, progress must be None: {cards['C']['progress']!r}"


# ---------------------------------------------------------------------------
# 8. POST /links adds the edge to the board, DELETE /links removes it
# ---------------------------------------------------------------------------

def test_link_then_unlink_is_reflected_on_the_board(client):
    a = _create(client, "A")
    b = _create(client, "B")

    r = client.post("/api/plugins/kanban/links", json={"parent_id": a, "child_id": b})
    assert r.status_code == 200, r.text
    data = _board(client)
    assert "edges" in data, f"GET /board must expose a root 'edges' key: {sorted(data)}"
    assert data["edges"] == [{"parent": a, "child": b}], (
        f"after POST /links the board must list A->B: {data['edges']!r}"
    )

    r = client.delete("/api/plugins/kanban/links", params={"parent_id": a, "child_id": b})
    assert r.status_code == 200, r.text
    assert r.json()["ok"] is True, f"DELETE /links must report ok: {r.json()!r}"
    data = _board(client)
    assert data["edges"] == [], f"after DELETE /links the edge must be gone: {data['edges']!r}"
