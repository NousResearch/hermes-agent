"""Gateway /api/missions endpoints: list, detail, INBOX/escalation and the mission controls."""

from __future__ import annotations

import json
from pathlib import Path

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




# --- round-2 review: end-to-end profile wiring (dynamic proof mirror) ---


def _make_tree(root, month_name, mission_name, title):
    m = root / month_name / mission_name
    (m / "run").mkdir(parents=True)
    (m / "goal.md").write_text(f"# Goal: {title}\n", encoding="utf-8")
    (m / "plan.md").write_text("# Plan\n", encoding="utf-8")
    (m / "log.md").write_text("## [2026-12-20 10:00] init | start\n", encoding="utf-8")
    return m


def test_profile_query_param_scopes_the_mission_list(tmp_path, monkeypatch):
    """GET /api/missions?profile=profile-b must list profile-b missions, not the default-home ones."""
    from hermes_cli import profiles as profiles_mod

    monkeypatch.delenv("HERMES_MISSIONS_ROOT", raising=False)
    fake_user_home = tmp_path / "userhome"
    fake_user_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_user_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_user_home))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    default_root = fake_user_home / "plans"
    _make_tree(default_root, "2026-12", "2026-12-20_1000_default-home", "Default home mission")
    profile_home = profiles_mod.get_profile_dir("profile-b")
    profile_home.mkdir(parents=True, exist_ok=True)
    (profile_home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    _make_tree(profile_home / "plans", "2026-12", "2026-12-20_1001_profile-b", "Profile B mission")

    app = FastAPI()
    app.include_router(missions_router.router)
    client = TestClient(app)

    scoped = client.get("/api/missions", params={"profile": "profile-b"})
    assert scoped.status_code == 200
    ids = [m["id"] for m in scoped.json()["missions"]]
    assert ids == ["2026-12-20_1001_profile-b"]
    assert "2026-12-20_1000_default-home" not in ids

    unscoped = client.get("/api/missions")
    assert unscoped.status_code == 200
    assert [m["id"] for m in unscoped.json()["missions"]] == ["2026-12-20_1000_default-home"]

    detail = client.get("/api/missions/2026-12-20_1001_profile-b", params={"profile": "profile-b"})
    assert detail.status_code == 200
    assert detail.json()["title"] == "Profile B mission"
    assert client.get("/api/missions/2026-12-20_1000_default-home", params={"profile": "profile-b"}).status_code == 404


def test_profile_scope_honors_missions_root_override(tmp_path, monkeypatch):
    from hermes_cli import profiles as profiles_mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    pb = profiles_mod.get_profile_dir("profile-b")
    pb.mkdir(parents=True, exist_ok=True)
    (pb / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    override = tmp_path / "override-plans"
    _make_tree(override, "2026-12", "2026-12-20_1002_override", "Override mission")
    monkeypatch.setenv("HERMES_MISSIONS_ROOT", str(override))
    app = FastAPI()
    app.include_router(missions_router.router)
    client = TestClient(app)
    resp = client.get("/api/missions", params={"profile": "profile-b"})
    assert resp.status_code == 200
    assert [m["id"] for m in resp.json()["missions"]] == ["2026-12-20_1002_override"]


def test_pause_sets_flag_and_detail_surfaces_token(client, missions_root):
    resp = client.post("/api/missions/2026-12-19_0320_web-mission/pause")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True and body["paused"] is True and body["token"]
    flag = missions_root / "2026-12" / "2026-12-19_0320_web-mission" / "run" / "PAUSE"
    assert flag.exists() and flag.read_text(encoding="utf-8").strip() == body["token"]
    detail = client.get("/api/missions/2026-12-19_0320_web-mission").json()
    assert detail["pause_token"] == body["token"]


def test_detail_pause_token_absent_without_pause(client):
    detail = client.get("/api/missions/2026-12-19_0320_web-mission").json()
    assert detail["pause_token"] is None


def test_resume_requires_matching_token(client, missions_root):
    mission = missions_root / "2026-12" / "2026-12-19_0320_web-mission"
    pause = client.post("/api/missions/2026-12-19_0320_web-mission/pause").json()
    bad = client.post("/api/missions/2026-12-19_0320_web-mission/resume", json={"token": "nope"})
    assert bad.status_code == 400
    assert (mission / "run" / "PAUSE").exists()
    empty = client.post("/api/missions/2026-12-19_0320_web-mission/resume", json={"token": ""})
    assert empty.status_code == 400
    good = client.post("/api/missions/2026-12-19_0320_web-mission/resume", json={"token": pause["token"]})
    assert good.status_code == 200, good.text
    assert good.json()["resumed"] is True
    assert not (mission / "run" / "PAUSE").exists()
    state = json.loads((mission / "run" / "state.json").read_text(encoding="utf-8"))
    assert state["last_stop"] == "acknowledged" and state["pending_eval"] == "INBOX"
    assert state["pending_gen"] == 2
    assert state["ack_in_flight"] == "tok-should-not-leak"


def test_resume_refused_when_not_paused(client):
    resp = client.post("/api/missions/2026-12-19_0320_web-mission/resume", json={"token": "x"})
    assert resp.status_code == 400


def test_sleep_sets_flag(client, missions_root):
    resp = client.post("/api/missions/2026-12-19_0320_web-mission/sleep")
    assert resp.status_code == 200, resp.text
    assert resp.json()["sleeping"] is True
    assert (missions_root / "2026-12" / "2026-12-19_0320_web-mission" / "run" / "SLEEP").exists()


def test_start_refuses_unfilled_goal(client, missions_root):
    mission = missions_root / "2026-12" / "2026-12-19_0320_web-mission"
    (mission / "goal.md").write_text(
        "# Goal: x\n\n## Constraints\n- <hard rules the executor must never break>\n", encoding="utf-8"
    )
    resp = client.post("/api/missions/2026-12-19_0320_web-mission/start", json={})
    assert resp.status_code == 400
    assert "unfilled" in resp.json()["detail"]


def test_start_refuses_live_spine(client, missions_root):
    import os

    mission = missions_root / "2026-12" / "2026-12-19_0320_web-mission"
    (mission / "run" / "spine.json").write_text(json.dumps({"spine": "daemon", "extra": [], "handle": ""}), encoding="utf-8")
    (mission / "run" / "pid").write_text(json.dumps({"pid": os.getpid(), "birth": 0.0}), encoding="utf-8")
    resp = client.post("/api/missions/2026-12-19_0320_web-mission/start", json={})
    assert resp.status_code == 400
    assert "live" in resp.json()["detail"]


def test_wake_and_start_unavailable_without_mission_runtime(client, monkeypatch):
    def _no_runtime():
        raise registry.MissionControlUnavailable(
            "missions are not available in this build (hermes mission CLI missing)"
        )

    # Simulate a build without hermes_cli.mission (the combined branch carries it).
    monkeypatch.setattr(registry, "_mission_runtime", _no_runtime)
    wake = client.post("/api/missions/2026-12-19_0320_web-mission/wake")
    assert wake.status_code == 503
    assert "missions are not available" in wake.json()["detail"]
    start = client.post("/api/missions/2026-12-19_0320_web-mission/start", json={})
    assert start.status_code == 503


def test_wake_clears_sleep_when_the_runtime_is_present(client, missions_root):
    mission = missions_root / "2026-12" / "2026-12-19_0320_web-mission"
    (mission / "run" / "SLEEP").write_text("", encoding="utf-8")
    wake = client.post("/api/missions/2026-12-19_0320_web-mission/wake")
    assert wake.status_code == 200
    body = wake.json()
    assert body["ok"] is True
    assert body["sleep_cleared"] is True
    assert body["woke"] is False
    assert "no recorded spine" in body["detail"]
    assert not (mission / "run" / "SLEEP").exists()


def test_controls_404_unknown_mission(client):
    assert client.post("/api/missions/nope/pause").status_code == 404
    assert client.post("/api/missions/nope/sleep").status_code == 404
    assert client.post("/api/missions/nope/resume", json={"token": "x"}).status_code == 404
