"""``GET /board?cards=compact`` sends what a card draws; callers that do not ask get every field, as before."""

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb

BOARD = "/api/plugins/kanban/board"
LONG = "the start of a description " + "x" * 5_000


@pytest.fixture
def client(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    plugin = Path(__file__).resolve().parents[2] / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("hermes_kanban_plugin_compact_test", plugin)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    app = FastAPI()
    app.include_router(mod.router, prefix="/api/plugins/kanban")
    return TestClient(app)


def _cards(board):
    return {t["id"]: t for col in board["columns"] for t in col["tasks"]}


def test_compact_board_draws_the_same_cards_from_far_less(client):
    def create(**task):
        return client.post("/api/plugins/kanban/tasks", json=task).json()["task"]["id"]

    parent = create(title="parent", body=LONG, priority=2, tenant="acme")
    create(title="child", body=LONG, parents=[parent])
    for title in ("first", "second"):
        done = create(title=title, body=LONG)
        reply = client.patch(f"/api/plugins/kanban/tasks/{done}", json={"status": "done", "result": LONG, "summary": LONG})
        assert reply.status_code == 200, reply.text
    client.post(f"/api/plugins/kanban/tasks/{parent}/comments", json={"body": "hello"})

    full = client.get(BOARD)
    compact = client.get(BOARD, params={"cards": "compact"})

    # The old answer is untouched for a caller that does not ask, or asks for something unknown.
    assert "cards" not in full.json()
    assert _cards(full.json())[parent]["body"] == LONG
    assert _cards(client.get(BOARD, params={"cards": "later"}).json())[parent]["body"] == LONG

    # Same columns, same cards, same order.
    def order(board):
        return [(col["name"], [t["id"] for t in col["tasks"]]) for col in board["columns"]]

    assert compact.json()["cards"] == "compact"
    assert order(compact.json()) == order(full.json())
    assert len(compact.content) * 5 < len(full.content)

    # Every drawn value agrees; an absent field is one the full card has empty.
    drawn = ("title", "status", "assignee", "priority", "tenant", "created_at", "started_at", "last_heartbeat_at",
             "block_kind", "comment_count", "progress", "warnings", "current_run_started_at", "latest_summary")
    small = _cards(compact.json())
    for task_id, card in _cards(full.json()).items():
        for field in drawn:
            assert (small[task_id].get(field) or None) == (card.get(field) or None), field
        assert sum(small[task_id].get("link_counts", {}).values()) == sum(card["link_counts"].values())
        shown = card["latest_summary"] or card["body"]
        assert shown.startswith(small[task_id].get("latest_summary") or small[task_id]["body"])
