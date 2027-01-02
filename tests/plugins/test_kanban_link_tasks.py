"""GET /tasks/:id includes `link_tasks` — {id, title, status} rows for every
parent/child — so the desktop drawer renders titles instead of raw ids
(#kanban-modal). Same router-on-bare-FastAPI harness as the attachments tests.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


def _load_plugin_router():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    assert plugin_file.exists(), f"plugin file missing: {plugin_file}"
    spec = importlib.util.spec_from_file_location(
        "hermes_dashboard_plugin_kanban_linktasks_test", plugin_file,
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.router


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def api(kanban_home):
    app = FastAPI()
    app.include_router(_load_plugin_router(), prefix="/api/plugins/kanban")
    return TestClient(app)


def test_link_tasks_resolves_titles_both_sides(kanban_home, api):
    conn = kbc.connect()
    try:
        parent = kb.create_task(conn, title="Parent title")
        child = kb.create_task(conn, title="Child title")
        kb.link_tasks(conn, parent_id=parent, child_id=child)
    finally:
        conn.close()

    # The child's detail: parents resolve, children stay empty.
    detail = api.get(f"/api/plugins/kanban/tasks/{child}").json()
    assert detail["links"] == {"parents": [parent], "children": []}
    assert [(row["id"], row["title"]) for row in detail["link_tasks"]] == [(parent, "Parent title")]
    assert detail["link_tasks"][0]["status"]

    # The parent's detail: children resolve.
    detail = api.get(f"/api/plugins/kanban/tasks/{parent}").json()
    assert detail["links"] == {"parents": [], "children": [child]}
    assert [(row["id"], row["title"]) for row in detail["link_tasks"]] == [(child, "Child title")]


def test_link_tasks_empty_when_no_links(kanban_home, api):
    conn = kbc.connect()
    try:
        task_id = kb.create_task(conn, title="Loner")
    finally:
        conn.close()

    detail = api.get(f"/api/plugins/kanban/tasks/{task_id}").json()
    assert detail["links"] == {"parents": [], "children": []}
    assert detail["link_tasks"] == []


def _board_cards(api, **params):
    board = api.get("/api/plugins/kanban/board", params=params).json()
    return {t["id"]: t for col in board["columns"] for t in col["tasks"]}


def _create_task(api, **task):
    return api.post("/api/plugins/kanban/tasks", json=task).json()["task"]["id"]


def _lineage_root(cards, task_id):
    """Connected component shared with ``task_id`` over the cards' ``links``."""
    seen, stack = {task_id}, [task_id]
    while stack:
        current = stack.pop()
        links = cards[current].get("links") or {}
        for other in [*links.get("parents", []), *links.get("children", [])]:
            if other in cards and other not in seen:
                seen.add(other)
                stack.append(other)
    return frozenset(seen)


def test_board_compact_cards_carry_links_added_through_the_api(kanban_home, api):
    parent = _create_task(api, title="Parent")
    child = _create_task(api, title="Child")
    solo = _create_task(api, title="Solo")
    assert api.post("/api/plugins/kanban/links", json={"parent_id": parent, "child_id": child}).status_code == 200

    cards = _board_cards(api, cards="compact")
    assert cards[parent]["links"] == {"parents": [], "children": [child]}
    assert cards[child]["links"] == {"parents": [parent], "children": []}
    assert cards[solo]["links"] == {"parents": [], "children": []}


def test_board_compact_cards_keep_links_and_group_into_lineages(kanban_home, api):
    parent = _create_task(api, title="parent")
    child = _create_task(api, title="child", parents=[parent])
    grandchild = _create_task(api, title="grandchild", parents=[child])
    solo = _create_task(api, title="solo")

    cards = _board_cards(api, cards="compact")

    assert cards[parent]["links"] == {"parents": [], "children": [child]}
    assert cards[child]["links"] == {"parents": [parent], "children": [grandchild]}
    assert cards[grandchild]["links"] == {"parents": [child], "children": []}
    assert cards[solo]["links"] == {"parents": [], "children": []}
    assert cards[solo]["link_counts"] == {"parents": 0, "children": 0}
    assert cards[parent]["link_counts"] == {"parents": 0, "children": 1}
    assert cards[child]["link_counts"] == {"parents": 1, "children": 1}
    assert cards[grandchild]["link_counts"] == {"parents": 1, "children": 0}

    lineage = _lineage_root(cards, parent)
    assert {parent, child, grandchild} <= lineage
    assert _lineage_root(cards, grandchild) == lineage
    assert _lineage_root(cards, solo) == frozenset({solo})


def test_board_compact_links_and_link_counts_match_the_full_board(kanban_home, api):
    parent = _create_task(api, title="parent")
    child = _create_task(api, title="child", parents=[parent])
    grandchild = _create_task(api, title="grandchild", parents=[child])
    solo = _create_task(api, title="solo")

    full = _board_cards(api)
    compact = _board_cards(api, cards="compact")
    assert set(compact) == set(full) == {parent, child, grandchild, solo}
    for task_id, card in full.items():
        assert compact[task_id].get("link_counts") == card["link_counts"], task_id
        assert compact[task_id].get("links") == card["links"], task_id
