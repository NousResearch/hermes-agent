"""C7b gateway endpoints: mission-scoped sessions + session transcript (read-only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import mission_registry as registry
from hermes_cli.web_routers import missions as missions_router
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, TitleSource
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope


def _build_store(home: Path, sessions: list[dict], transcripts: dict[str, list[tuple[str, str]]]):
    home.mkdir(parents=True, exist_ok=True)
    handle = open_persistence(profile_scope(home=home), eager=True)
    for spec in sessions:
        handle.sessions.create(NewSession(session_id=spec["id"], source=spec.get("source", "oneshot")))
        if spec.get("title"):
            handle.sessions.set_title(spec["id"], spec["title"])
            if spec.get("title_source") == "derived":
                handle.sessions.set_title_source(spec["id"], TitleSource.DERIVED)
        if spec.get("archived"):
            handle.sessions.set_archived(spec["id"], True)
    for sid, messages in transcripts.items():
        for role, content in messages:
            handle.messages.append(sid, NewMessage(role=role, content=content))
    handle.close()


@pytest.fixture()
def mission_env(tmp_path, monkeypatch):
    root = tmp_path / "plans"
    month = root / "2026-12"
    mission = month / "2026-12-19_0320_web-mission"
    (mission / "directives").mkdir(parents=True)
    (mission / "run").mkdir()
    (mission / "goal.md").write_text("# Goal: Web mission title\n", encoding="utf-8")
    (mission / "plan.md").write_text("# Plan\n", encoding="utf-8")
    (mission / "status.md").write_text("status\n", encoding="utf-8")
    (mission / "log.md").write_text("## [2026-12-19 03:09] init | start\n", encoding="utf-8")
    (mission / "run" / "state.json").write_text(
        json.dumps({
            "cycle": 7,
            "executor_session": "local-exec",
            "evaluator_sessions": ["local-eval-1", "local-eval-2"],
            "profile": "mission-executor",
            "evaluator_profile": "mission-evaluator",
            "started_at": "2026-12-19T03:09:11",
            "in_flight": {"role": "executor", "token": "tok-should-not-leak", "cycle": 8},
        }),
        encoding="utf-8",
    )
    (mission / "run" / "supervisor.log").write_text(
        "[2026-12-19 09:58] verdict | CONTINUE (directive 0001 <- 0001-x.md)\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_MISSIONS_ROOT", str(root))

    exec_home = tmp_path / "homes" / "mission-executor"
    eval_home = tmp_path / "homes" / "mission-evaluator"
    _build_store(
        exec_home,
        [
            {"id": "local-exec", "title": "mission missions-view — executor cycle 7"},
            {"id": "local-child", "source": "subagent", "title": "child title", "title_source": "derived"},
        ],
        {"local-exec": [("user", "cycle brief"), ("assistant", "cycle answer")]},
    )
    _build_store(
        eval_home,
        [
            {"id": "local-eval-1", "title": "mission missions-view — evaluator d0001"},
            {"id": "local-eval-2", "title": "mission missions-view — evaluator d0002", "archived": True},
        ],
        {"local-eval-2": [("user", "evaluate d0002"), ("assistant", "verdict: CONTINUE")]},
    )
    homes = {"mission-executor": exec_home, "mission-evaluator": eval_home}
    monkeypatch.setattr(
        registry, "_open_profile_reader", lambda profile: open_persistence_reader(homes[profile])
    )
    app = FastAPI()
    app.include_router(missions_router.router)
    return TestClient(app), mission


def test_mission_sessions_returns_executor_and_evaluator_rows(mission_env):
    client, _mission = mission_env
    response = client.get("/api/missions/2026-12-19_0320_web-mission/sessions")
    assert response.status_code == 200
    payload = response.json()
    assert payload["mission_id"] == "2026-12-19_0320_web-mission"
    rows = payload["sessions"]
    assert [(r["role"], r["session_id"]) for r in rows] == [
        ("executor", "local-exec"),
        ("evaluator", "local-eval-1"),
        ("evaluator", "local-eval-2"),
    ]
    executor = rows[0]
    assert executor["found"] is True
    assert executor["profile"] == "mission-executor"
    assert executor["title"] == "mission missions-view — executor cycle 7"
    assert executor["title_source"] == "user"
    assert executor["archived"] is False
    assert executor["source"] == "oneshot"
    assert executor["message_count"] == 2
    assert executor["created_at"]
    ev1, ev2 = rows[1], rows[2]
    assert ev1["profile"] == "mission-evaluator" and ev1["archived"] is False
    assert ev1["title"] == "mission missions-view — evaluator d0001"
    assert ev2["archived"] is True
    assert ev2["title_source"] == "user"


def test_mission_sessions_unknown_ids_are_unfound(mission_env, tmp_path):
    client, mission = mission_env
    state = json.loads((mission / "run" / "state.json").read_text())
    state["evaluator_sessions"] = ["local-eval-1", "local-missing"]
    (mission / "run" / "state.json").write_text(json.dumps(state))
    rows = client.get("/api/missions/2026-12-19_0320_web-mission/sessions").json()["sessions"]
    missing = rows[-1]
    assert missing["session_id"] == "local-missing"
    assert missing["found"] is False
    assert missing["title"] is None and missing["archived"] is None


def test_mission_sessions_404_for_unknown_mission(mission_env):
    client, _mission = mission_env
    assert client.get("/api/missions/nope/sessions").status_code == 404


def test_transcript_for_executor_session(mission_env):
    client, _mission = mission_env
    response = client.get(
        "/api/missions/2026-12-19_0320_web-mission/sessions/local-exec/messages"
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == "local-exec"
    assert payload["role"] == "executor"
    assert payload["profile"] == "mission-executor"
    assert payload["found"] is True
    assert payload["count"] == 2
    assert [m["role"] for m in payload["messages"]] == ["user", "assistant"]
    assert payload["messages"][0]["content"] == "cycle brief"
    assert payload["messages"][1]["content"] == "cycle answer"


def test_transcript_for_evaluator_session_uses_evaluator_profile(mission_env):
    client, _mission = mission_env
    payload = client.get(
        "/api/missions/2026-12-19_0320_web-mission/sessions/local-eval-2/messages"
    ).json()
    assert payload["role"] == "evaluator"
    assert payload["profile"] == "mission-evaluator"
    assert payload["found"] is True
    assert [m["role"] for m in payload["messages"]] == ["user", "assistant"]
    assert payload["messages"][1]["content"] == "verdict: CONTINUE"


def test_transcript_404_when_session_not_part_of_mission(mission_env):
    client, _mission = mission_env
    response = client.get(
        "/api/missions/2026-12-19_0320_web-mission/sessions/local-child/messages"
    )
    assert response.status_code == 404
    assert "not recorded for mission" in response.json()["detail"]


def test_missing_profile_store_yields_unfound_rows_and_empty_transcript(mission_env, monkeypatch):
    client, _mission = mission_env

    def _boom(_profile):
        raise FileNotFoundError("no store here")

    monkeypatch.setattr(registry, "_open_profile_reader", _boom)
    rows = client.get("/api/missions/2026-12-19_0320_web-mission/sessions").json()["sessions"]
    assert [r["found"] for r in rows] == [False, False, False]
    payload = client.get(
        "/api/missions/2026-12-19_0320_web-mission/sessions/local-exec/messages"
    ).json()
    assert payload["found"] is False
    assert payload["messages"] == [] and payload["count"] == 0


def test_sessions_read_never_writes_state_json(mission_env):
    client, mission = mission_env
    state_file = mission / "run" / "state.json"
    before = state_file.read_bytes()
    client.get("/api/missions/2026-12-19_0320_web-mission/sessions")
    client.get("/api/missions/2026-12-19_0320_web-mission/sessions/local-exec/messages")
    assert state_file.read_bytes() == before
    assert not (mission / "run" / "PAUSE").exists()
