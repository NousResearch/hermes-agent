"""Tests for kb.board_snapshot and `hermes kanban snapshot`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _seed():
    with kbc.connect() as conn:
        ready = kb.create_task(conn, title="ready one", body="first line\nsecond line", assignee="default")
        blocked = kb.create_task(conn, title="blocked one", assignee="default", initial_status="blocked")
        parent = kb.create_task(conn, title="parent", assignee="default")
        child = kb.create_task(conn, title="child", assignee="default", parents=[parent])
        done = kb.create_task(conn, title="done one", assignee="default")
        assert kb.complete_task(conn, done, result="shipped")
        assert kb.get_task(conn, child).status == "todo"
    return {"ready": ready, "blocked": blocked, "parent": parent, "child": child, "done": done}


def test_board_snapshot_buckets_tasks_by_status(kanban_home):
    ids = _seed()
    with kbc.connect() as conn:
        snap = kb.board_snapshot(conn)

    assert snap["schema"] == 1
    assert snap["counts"]["by_status"]["ready"] >= 1
    assert ids["ready"] in {t["id"] for t in snap["sections"]["ready"]}
    assert ids["child"] not in {t["id"] for t in snap["sections"]["ready"]}
    assert snap["sections"]["todo"][0]["id"] == ids["child"]
    assert snap["sections"]["todo"][0]["parents"] == [ids["parent"]]
    assert snap["sections"]["blocked"][0]["id"] == ids["blocked"]
    assert snap["sections"]["recent_completed"][0]["id"] == ids["done"]

    entry = next(t for t in snap["sections"]["ready"] if t["id"] == ids["ready"])
    assert entry["body_preview"] == "first line"
    assert entry["parents"] == []


def test_snapshot_cli_json_roundtrips(kanban_home):
    _seed()
    data = json.loads(kc.run_slash("snapshot --json"))
    assert data["schema"] == 1
    assert isinstance(data["board"], str)
    assert data["sections"]["done"] == []  # done tasks only appear under recent_completed
    assert data["sections"]["recent_completed"]


def test_snapshot_out_writes_a_file(kanban_home, tmp_path):
    _seed()
    out = tmp_path / "snap" / "board.json"
    text = kc.run_slash(f"snapshot --out {out}")
    assert "Snapshot written:" in text
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == 1
    assert not list(out.parent.glob("*.tmp"))
