"""Gateway /api/missions endpoints: list, detail, INBOX append, escalation decision."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import mission_registry as registry
from hermes_cli.web_routers import missions as missions_router


@pytest.fixture()
def missions_root(tmp_path, monkeypatch):
    root = tmp_path / "plans"
    month = root / "2026-12"
    mission = month / "2026-12-19_0320_web-mission"
    (mission / "directives").mkdir(parents=True)
    (mission / "run").mkdir()
    (mission / "goal.md").write_text("# Goal: Web mission title\n", encoding="utf-8")
    (mission / "plan.md").write_text("# Plan\n", encoding="utf-8")
    (mission / "status.md").write_text("status\n", encoding="utf-8")
    (mission / "log.md").write_text("## [2026-12-19 03:09] init | start\n", encoding="utf-8")
    (mission / "INBOX.md").write_text("# INBOX\n\n- [2026-12-19 08:00] human: seed\n", encoding="utf-8")
    (mission / "run" / "state.json").write_text(
        json.dumps({
            "cycle": 7,
            "executor_session": "local-exec",
            "profile": "mission-executor",
            "evaluator_profile": "mission-evaluator",
            "started_at": "2026-12-19T03:09:11",
            "pending_eval": None,
            "pending_gen": 1,
            "in_flight": {"role": "executor", "token": "tok-should-not-leak", "cycle": 8},
        }),
        encoding="utf-8",
    )
    (mission / "run" / "supervisor.log").write_text(
        "[2026-12-19 09:58] verdict | CONTINUE (directive 0001 <- 0001-x.md)\n"
        "[2026-12-19 09:58] executor-start | cycle 8\n",
        encoding="utf-8",
    )
    (mission / "directives" / "0001-x.md").write_text(
        "# Directive 0001 — Do the thing\nverdict: CONTINUE\ncycle: 7\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_MISSIONS_ROOT", str(root))
    return root


@pytest.fixture()
def client(missions_root):
    app = FastAPI()
    app.include_router(missions_router.router)
    return TestClient(app)


def test_list_endpoint(client):
    resp = client.get("/api/missions")
    assert resp.status_code == 200
    body = resp.json()
    assert [m["id"] for m in body["missions"]] == ["2026-12-19_0320_web-mission"]
    row = body["missions"][0]
    assert row["state"] == "running"
    assert row["cycle"] == 7
    assert row["last_verdict"] == "CONTINUE"
    assert row["title"] == "Web mission title"
    assert "tok-should-not-leak" not in resp.text


def test_detail_endpoint_and_404(client):
    resp = client.get("/api/missions/2026-12-19_0320_web-mission")
    assert resp.status_code == 200
    detail = resp.json()
    assert detail["timeline"]["directives"][0]["number"] == 1
    assert detail["supervisor_log_tail"][-1].endswith("executor-start | cycle 8")
    assert detail["sessions"]["executor"] == "local-exec"
    assert detail["inbox"][0]["text"] == "seed"
    assert detail["inbox"][0]["role"] == "human"
    assert "tok-should-not-leak" not in resp.text
    assert client.get("/api/missions/nope").status_code == 404
    assert client.get("/api/missions/..%2Fetc").status_code == 404


def test_inbox_post_appends_and_validates(client, missions_root):
    mission = missions_root / "2026-12" / "2026-12-19_0320_web-mission"
    resp = client.post("/api/missions/2026-12-19_0320_web-mission/inbox", json={"text": "operator note"})
    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    assert "human: operator note" in (mission / "INBOX.md").read_text(encoding="utf-8")
    assert client.post("/api/missions/2026-12-19_0320_web-mission/inbox", json={"text": "  "}).status_code == 400
    assert client.post("/api/missions/nope/inbox", json={"text": "x"}).status_code == 404


def test_escalation_approve_and_deny(client, missions_root):
    mission = missions_root / "2026-12" / "2026-12-19_0320_web-mission"
    (mission / "run" / "PAUSE").write_text("pause-token", encoding="utf-8")
    (mission / "run" / "ESCALATION.md").write_text("# Escalation\n\nblocked\n", encoding="utf-8")

    denied = client.post("/api/missions/2026-12-19_0320_web-mission/escalation", json={"decision": "deny", "text": "later"})
    assert denied.status_code == 200
    assert denied.json()["paused"] is True
    assert (mission / "run" / "PAUSE").exists()

    approved = client.post("/api/missions/2026-12-19_0320_web-mission/escalation", json={"decision": "approve", "text": "go"})
    assert approved.status_code == 200
    assert approved.json()["pause_released"] is True
    assert not (mission / "run" / "PAUSE").exists()
    state = json.loads((mission / "run" / "state.json").read_text(encoding="utf-8"))
    assert state["pending_eval"] == "INBOX"
    assert state["ack_in_flight"] == "tok-should-not-leak"
    assert state["pending_gen"] == 2
    assert client.post("/api/missions/2026-12-19_0320_web-mission/escalation", json={"decision": "bogus"}).status_code == 400
