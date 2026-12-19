"""Mission registry read model: discovery, state derivation, detail, operator actions."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from hermes_cli import mission_registry as registry


def make_mission(
    tmp_path: Path,
    name: str = "2026-12-19_0300_test-mission",
    *,
    goal: str = "# Goal: Test mission title\n\nbody\n",
    state: dict | None = None,
    write_state: bool = True,
    supervisor_log: str | None = None,
    directives: dict[str, str] | None = None,
    inbox: str | None = None,
    flags: dict[str, str] | None = None,
    escalation: str | None = None,
    legacy: bool = False,
) -> Path:
    month = tmp_path / "plans" / name[:7]
    mission = month / name
    (mission / "directives").mkdir(parents=True, exist_ok=True)
    (mission / "run").mkdir(exist_ok=True)
    if legacy:
        (mission / "plan.md").write_text("# Mission: Legacy mission\n", encoding="utf-8")
        (mission / "log.md").write_text(
            "## [2026-12-18 06:18] init | Legacy start\n"
            "## [2026-12-18 07:15] checkpoint | e2e GOAL_MET clean sleep\n",
            encoding="utf-8",
        )
        return mission
    (mission / "goal.md").write_text(goal, encoding="utf-8")
    (mission / "plan.md").write_text("# Plan\n", encoding="utf-8")
    (mission / "status.md").write_text("status\n", encoding="utf-8")
    (mission / "log.md").write_text(
        f"## [{datetime.now().strftime('%Y-%m-%d %H:%M')}] init | start\n", encoding="utf-8"
    )
    if inbox is not None:
        (mission / "INBOX.md").write_text(inbox, encoding="utf-8")
    if write_state:
        base = {
            "cycle": 3,
            "executor_session": "local-abc",
            "profile": "mission-executor",
            "evaluator_profile": "mission-evaluator",
            "started_at": (datetime.now() - timedelta(minutes=5)).isoformat(),
            "pending_eval": None,
            "in_flight": None,
            "last_stop": "exited",
            "pending_gen": 1,
        }
        if state:
            base.update(state)
        (mission / "run" / "state.json").write_text(json.dumps(base), encoding="utf-8")
    if supervisor_log is not None:
        (mission / "run" / "supervisor.log").write_text(supervisor_log, encoding="utf-8")
    for fname, content in (flags or {}).items():
        (mission / "run" / fname).write_text(content, encoding="utf-8")
    if escalation is not None:
        (mission / "run" / "ESCALATION.md").write_text(escalation, encoding="utf-8")
    for filename, text in (directives or {}).items():
        (mission / "directives" / filename).write_text(text, encoding="utf-8")
    return mission


def test_discovery_ignores_non_mission_dirs(tmp_path):
    make_mission(tmp_path, "2026-12-19_0300_protocol")
    make_mission(tmp_path, "2026-12-18_0618_legacy", legacy=True)
    # A month child without goal.md and without plan.md+log.md is not a mission.
    notes = tmp_path / "plans" / "2026-12" / "notes"
    notes.mkdir(parents=True)
    (notes / "readme.txt").write_text("x", encoding="utf-8")
    # A non-month dir is not scanned.
    (tmp_path / "plans" / "current").mkdir(parents=True)

    found = registry.mission_dirs(tmp_path / "plans")
    kinds = {d.name: kind for d, kind in found}
    assert kinds == {
        "2026-12-19_0300_protocol": "protocol",
        "2026-12-18_0618_legacy": "legacy",
    }


def test_list_rows_and_state_derivation(tmp_path):
    make_mission(tmp_path, "2026-12-19_0301_running", state={"in_flight": {"role": "executor", "token": "secret", "cycle": 4}})
    make_mission(tmp_path, "2026-12-19_0302_evaluating", state={"pending_eval": "CYCLE_END"})
    make_mission(tmp_path, "2026-12-19_0303_paused", flags={"PAUSE": "tok"})
    make_mission(tmp_path, "2026-12-19_0304_escalated", flags={"PAUSE": "tok"}, escalation="# Escalation\n\nhelp\n")
    make_mission(
        tmp_path,
        "2026-12-19_0305_sleeping",
        flags={"SLEEP": ""},
        supervisor_log="[2026-12-19 08:00] verdict | CONTINUE (directive 0003 <- 0003-x.md)\n",
    )
    make_mission(
        tmp_path,
        "2026-12-19_0306_completed",
        flags={"SLEEP": ""},
        supervisor_log="[2026-12-19 08:00] verdict | GOAL_MET (directive 0004 <- 0004-y.md)\n",
    )
    make_mission(tmp_path, "2026-12-19_0307_idle")

    rows = {row["id"]: row for row in registry.list_missions(tmp_path / "plans")}
    assert rows["2026-12-19_0301_running"]["state"] == "running"
    assert rows["2026-12-19_0301_running"]["in_flight"] == {"role": "executor", "cycle": 4, "directive": None, "attempt": None}
    assert "secret" not in json.dumps(rows["2026-12-19_0301_running"])
    assert rows["2026-12-19_0302_evaluating"]["state"] == "evaluating"
    assert rows["2026-12-19_0303_paused"]["state"] == "paused"
    assert rows["2026-12-19_0304_escalated"]["state"] == "escalated"
    assert rows["2026-12-19_0305_sleeping"]["state"] == "sleeping"
    assert rows["2026-12-19_0306_completed"]["state"] == "completed"
    assert rows["2026-12-19_0307_idle"]["state"] == "idle"

    row = rows["2026-12-19_0306_completed"]
    for key in (
        "id", "name", "state", "cycle", "last_verdict", "age_seconds", "flags",
        "profile", "evaluator_profile", "executor_session", "evaluator_sessions", "updated_at",
    ):
        assert key in row
    assert row["last_verdict"] == "GOAL_MET"
    assert row["cycle"] == 3
    assert row["title"] == "Test mission title"
    assert isinstance(row["age_seconds"], int) and row["age_seconds"] >= 0
    assert rows["2026-12-19_0305_sleeping"]["last_verdict"] == "CONTINUE"
    assert rows["2026-12-19_0303_paused"]["flags"] == ["PAUSE"]


def test_missing_state_json_and_no_directives(tmp_path):
    mission = make_mission(tmp_path, "2026-12-19_0308_bare", write_state=False)
    assert not (mission / "run" / "state.json").exists()
    row = registry.mission_row(mission, "protocol")
    assert row["state"] == "idle"
    assert row["cycle"] is None
    assert row["last_verdict"] is None
    assert isinstance(row["age_seconds"], int)
    detail = registry.mission_detail("2026-12-19_0308_bare", tmp_path / "plans")
    assert detail["timeline"]["directives"] == []
    assert detail["supervisor_log_tail"] == []
    assert detail["inbox"] == []
    assert detail["escalation"]["present"] is False


def test_last_verdict_falls_back_to_newest_directive(tmp_path):
    make_mission(
        tmp_path,
        "2026-12-19_0309_fallback",
        directives={
            "0001-first.md": "# Directive 0001 — First thing\nverdict: CONTINUE\ncycle: 0\n",
            "0002-second.md": "# Directive 0002 — Second thing\nverdict: REDIRECT\ncycle: 1\n",
        },
    )
    row = registry.mission_row(tmp_path / "plans" / "2026-12" / "2026-12-19_0309_fallback", "protocol")
    assert row["last_verdict"] == "REDIRECT"


def test_detail_timeline_inbox_escalation_and_log_tail(tmp_path):
    log_lines = "".join(f"[2026-12-19 08:{i:02d}:00] executor-start | cycle {i}\n" for i in range(150))
    log_lines += "[2026-12-19 09:00:00] verdict | CONTINUE (directive 0002 <- 0002-second.md)\n"
    inbox = (
        "# INBOX (human -> mission; executor acknowledges every entry)\n\n"
        "- [2026-12-19 08:20] human: first entry\n"
        "  wrapped continuation line\n"
        "- [2026-12-19 08:45] human: second entry\n"
    )
    make_mission(
        tmp_path,
        "2026-12-19_0310_detail",
        state={"in_flight": {"role": "evaluator", "token": "sekret", "directive": 3, "attempt": 1}, "pending_gen": 4},
        supervisor_log=log_lines,
        directives={
            "0001-first.md": "# Directive 0001 — First thing\nverdict: CONTINUE\ncycle: 0\n\nbody\n",
            "0002-second.md": "# Directive 0002 — Second thing\nverdict: CONTINUE\ncycle: 1\n",
        },
        inbox=inbox,
        flags={"PAUSE": "pausetok"},
        escalation="# Escalation\n\n[2026-12-19 09:10] something broke\n",
    )
    detail = registry.mission_detail("2026-12-19_0310_detail", tmp_path / "plans")
    assert detail["state"] == "escalated"
    assert detail["goal_title"] == "Test mission title"
    directives = detail["timeline"]["directives"]
    assert [d["number"] for d in directives] == [1, 2]
    assert directives[1]["title"] == "Second thing"
    assert directives[1]["verdict"] == "CONTINUE"
    assert directives[1]["cycle"] == 1
    assert len(detail["timeline"]["supervisor_events"]) == 151
    assert detail["timeline"]["log_entries"][0]["action"] == "init"
    assert len(detail["supervisor_log_tail"]) == 100
    assert detail["supervisor_log_tail"][-1].startswith("[2026-12-19 09:00:00] verdict")
    assert detail["inbox"] == [
        {"timestamp": "2026-12-19 08:20", "role": "human", "text": "first entry wrapped continuation line"},
        {"timestamp": "2026-12-19 08:45", "role": "human", "text": "second entry"},
    ]
    assert detail["escalation"]["present"] is True
    assert "something broke" in detail["escalation"]["text"]
    assert detail["sessions"] == {"executor": "local-abc", "evaluator": []}
    # Ephemeral tokens never leave the read model.
    assert "sekret" not in json.dumps(detail)
    assert detail["state_json"]["in_flight"]["token"] == "<redacted>"
    assert detail["state_json"]["pending_gen"] == 4


def test_path_traversal_guard(tmp_path):
    make_mission(tmp_path, "2026-12-19_0311_guard")
    for bad in ("../etc", "..", "2026-12/2026-12-19_0311_guard", "a/b", ""):
        with pytest.raises(registry.MissionNotFound):
            registry.mission_detail(bad, tmp_path / "plans")
    with pytest.raises(registry.MissionNotFound):
        registry.mission_detail("does-not-exist", tmp_path / "plans")


def test_append_inbox(tmp_path):
    mission = make_mission(tmp_path, "2026-12-19_0312_inbox", inbox="# INBOX\n\n- [2026-12-19 08:00] human: old\n")
    entry = registry.append_inbox(mission, "  hello\nworld  ")
    assert entry["text"] == "hello world"
    text = (mission / "INBOX.md").read_text(encoding="utf-8")
    assert text.endswith("human: hello world\n")
    assert text.count("human:") == 2
    with pytest.raises(ValueError):
        registry.append_inbox(mission, "   ")


def test_resolve_escalation_approve_releases_pause_and_resumes(tmp_path):
    mission = make_mission(
        tmp_path,
        "2026-12-19_0313_approve",
        state={"pending_gen": 5, "in_flight": {"role": "executor", "token": "exec-tok", "cycle": 6}, "pending_eval": None},
        flags={"PAUSE": "pause-tok"},
        escalation="# Escalation\n\nblocked\n",
        inbox="# INBOX\n\n",
    )
    result = registry.resolve_escalation_by_id("2026-12-19_0313_approve", "approve", "go ahead", tmp_path / "plans")
    assert result["decision"] == "approve"
    assert result["pause_released"] is True
    assert result["paused"] is False
    assert not (mission / "run" / "PAUSE").exists()
    state = json.loads((mission / "run" / "state.json").read_text(encoding="utf-8"))
    assert state["last_stop"] == "acknowledged"
    assert state["pending_eval"] == "INBOX"
    assert state["pending_gen"] == 6
    assert state["ack_in_flight"] == "exec-tok"
    inbox = (mission / "INBOX.md").read_text(encoding="utf-8")
    assert "human: APPROVED escalation: go ahead" in inbox


def test_resolve_escalation_deny_keeps_pause(tmp_path):
    mission = make_mission(
        tmp_path,
        "2026-12-19_0314_deny",
        state={"pending_gen": 2},
        flags={"PAUSE": "pause-tok"},
        escalation="# Escalation\n\nblocked\n",
        inbox="# INBOX\n\n",
    )
    result = registry.resolve_escalation_by_id("2026-12-19_0314_deny", "deny", "not now", tmp_path / "plans")
    assert result["pause_released"] is False
    assert result["paused"] is True
    assert (mission / "run" / "PAUSE").exists()
    state = json.loads((mission / "run" / "state.json").read_text(encoding="utf-8"))
    assert state["pending_eval"] is None
    assert state["pending_gen"] == 2
    assert "human: DENIED escalation: not now" in (mission / "INBOX.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        registry.resolve_escalation_by_id("2026-12-19_0314_deny", "maybe", "", tmp_path / "plans")


def test_clear_flag_if_ignores_a_newer_pause(tmp_path):
    mission = make_mission(tmp_path, "2026-12-19_0315_token", flags={"PAUSE": "new-token"})
    assert registry._clear_flag_if(mission, "PAUSE", "old-token") is False
    assert (mission / "run" / "PAUSE").read_text(encoding="utf-8") == "new-token"
    assert registry._clear_flag_if(mission, "PAUSE", "new-token") is True
    assert not (mission / "run" / "PAUSE").exists()


def test_legacy_mission_row(tmp_path):
    make_mission(tmp_path, "2026-12-18_0618_legacy", legacy=True)
    row = registry.mission_row(tmp_path / "plans" / "2026-12" / "2026-12-18_0618_legacy", "legacy")
    assert row["kind"] == "legacy"
    assert row["state"] == "completed"
    assert row["last_verdict"] == "GOAL_MET"
    assert row["cycle"] is None
    assert row["title"] == "Legacy mission"
    assert isinstance(row["age_seconds"], int) and row["age_seconds"] > 0
