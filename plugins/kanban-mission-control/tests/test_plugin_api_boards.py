"""/boards keeps the board switcher alive when one board cannot be read."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import plugin_api
from hermes_cli import kanban_db as kb


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(kb, "get_current_board", lambda: "good")
    monkeypatch.setattr(kb, "list_boards", lambda include_archived=False: [
        {"slug": "bad", "name": "Bad"},
        {"slug": "good", "name": "Good"},
    ])

    def counts(slug):
        if slug == "bad":
            raise RuntimeError("simulated unreadable board")
        return {"todo": 2, "archived": 1}

    monkeypatch.setattr(plugin_api, "_board_counts", counts)
    app = FastAPI()
    app.include_router(plugin_api.router)
    return TestClient(app)


def test_one_unreadable_board_does_not_fail_the_switcher(client):
    resp = client.get("/boards")
    assert resp.status_code == 200
    data = resp.json()
    assert data["current"] == "good"
    assert [b["slug"] for b in data["boards"]] == ["good"]
    assert data["boards"][0]["total"] == 2  # archived excluded, as before
    assert [e["slug"] for e in data["errors"]] == ["bad"]
    assert data["errors"][0]["detail_court"]


def test_all_boards_unreadable_still_returns_200_with_empty_list(monkeypatch):
    monkeypatch.setattr(kb, "get_current_board", lambda: "default")
    monkeypatch.setattr(kb, "list_boards", lambda include_archived=False: [{"slug": "bad"}])

    def fail(slug):
        raise RuntimeError("nope")

    monkeypatch.setattr(plugin_api, "_board_counts", fail)
    app = FastAPI()
    app.include_router(plugin_api.router)
    resp = TestClient(app).get("/boards")
    assert resp.status_code == 200
    assert resp.json()["boards"] == []
    assert len(resp.json()["errors"]) == 1
