"""CLI verb tests: parser wiring and the pure-file verbs (no real spines)."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pytest

from hermes_cli.subcommands.mission import build_mission_parser


def run_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="hermes-test")
    subparsers = parser.add_subparsers(dest="command")
    build_mission_parser(subparsers)
    args = parser.parse_args(["mission", *argv])
    return args.func(args)


def _mission_dir(tmp_path, slug="cli-goal") -> Path:
    return Path(glob.glob(str(tmp_path / "*" / f"*{slug}"))[0])


def _fill_goal(mission: Path) -> None:
    (mission / "goal.md").write_text(
        "# Goal: real\n\n## Constraints\n- x\n\n"
        "## Acceptance criteria\n- y\n\n## Done means\n- z\n",
        encoding="utf-8",
    )


def test_init_creates_mission(tmp_path, capsys):
    rc = run_cli(["init", "cli-goal", "--title", "CLI goal", "--root", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "mission:" in out and "goal.md" in out
    missions = list(tmp_path.glob("*/*cli-goal"))
    assert len(missions) == 1


def test_start_refuses_unfilled_goal(tmp_path):
    run_cli(["init", "cli-goal", "--root", str(tmp_path)])
    mission = _mission_dir(tmp_path)
    with pytest.raises(SystemExit, match="placeholders"):
        run_cli(["start", str(mission), "--spine", "daemon"])


def test_inbox_sleep_pause_resume_verbs(tmp_path, capsys):
    run_cli(["init", "cli-goal", "--root", str(tmp_path)])
    mission = _mission_dir(tmp_path)
    rc = run_cli(["inbox", str(mission), "please", "prioritize", "quality"])
    assert rc == 0
    inbox = (mission / "INBOX.md").read_text(encoding="utf-8")
    assert "human: please prioritize quality" in inbox

    assert run_cli(["sleep", str(mission)]) == 0
    assert (mission / "run" / "SLEEP").exists()
    assert run_cli(["wake", str(mission)]) == 0
    assert not (mission / "run" / "SLEEP").exists()

    assert run_cli(["pause", str(mission)]) == 0
    assert (mission / "run" / "PAUSE").exists()
    assert run_cli(["resume", str(mission)]) == 0
    assert not (mission / "run" / "PAUSE").exists()

    assert run_cli(["status", str(mission)]) == 0
    status_out = capsys.readouterr().out
    assert "spine:" in status_out and "flags:" in status_out


def test_start_persists_every_override(tmp_path, monkeypatch):
    """Regression: flag dests must match tunable keys — a mismatch silently
    drops the flag (both budget flags were dropped before the fix)."""
    from hermes_cli.mission import spines

    recorded: dict = {}
    monkeypatch.setattr(
        spines,
        "start_systemd",
        lambda store, extra: (
            recorded.update({"store": store, "extra": extra})
            or "hermes-mission-fake.service"
        ),
    )
    run_cli(["init", "cli-goal", "--root", str(tmp_path)])
    mission = _mission_dir(tmp_path)
    _fill_goal(mission)

    rc = run_cli(
        [
            "start",
            str(mission),
            "--spine",
            "systemd",
            "--profile",
            "work",
            "--stall-minutes",
            "7",
            "--max-turns",
            "33",
            "--run-budget",
            "1234",
            "--eval-budget",
            "555",
            "--evaluator-profile",
            "reviewer",
            "--poll-interval",
            "3",
            "--yolo",
        ]
    )
    assert rc == 0
    assert recorded["store"].root == mission.resolve()
    assert recorded["extra"] == ["--poll-interval", "3.0"]
    state = json.loads((mission / "run" / "state.json").read_text(encoding="utf-8"))
    assert state["stall_minutes"] == 7
    assert state["max_turns"] == 33
    assert state["run_budget_seconds"] == 1234  # --run-budget -> run_budget_seconds
    assert state["eval_run_budget_seconds"] == 555  # --eval-budget
    assert state["evaluator_profile"] == "reviewer"
    assert state["yolo"] is True
    assert state["profile"] == "work"
    assert state["spine"] == "systemd"


def test_start_no_yolo_turns_it_back_off(tmp_path, monkeypatch):
    from hermes_cli.mission import spines

    monkeypatch.setattr(
        spines, "start_systemd", lambda store, extra: "hermes-mission-fake.service"
    )
    run_cli(["init", "cli-goal", "--root", str(tmp_path)])
    mission = _mission_dir(tmp_path)
    _fill_goal(mission)
    run_cli(["start", str(mission), "--yolo"])
    state = json.loads((mission / "run" / "state.json").read_text(encoding="utf-8"))
    assert state["yolo"] is True
    run_cli(["start", str(mission), "--no-yolo"])
    state = json.loads((mission / "run" / "state.json").read_text(encoding="utf-8"))
    assert state["yolo"] is False


def test_wake_restarts_only_the_recorded_spine_configuration(tmp_path, monkeypatch):
    from hermes_cli.mission import spines

    recorded: dict = {}
    monkeypatch.setattr(
        spines,
        "start_systemd",
        lambda store, extra: (
            recorded.update({"extra": extra}) or "hermes-mission-fake.service"
        ),
    )
    run_cli(["init", "cli-goal", "--root", str(tmp_path)])
    mission = _mission_dir(tmp_path)
    _fill_goal(mission)
    # a recorded systemd spine with non-default launch arguments
    (mission / "run" / "spine.json").write_text(
        json.dumps(
            {
                "spine": "systemd",
                "extra": ["--poll-interval", "11"],
                "handle": "hermes-mission-old.service",
                "mission_dir": str(mission),
            }
        ),
        encoding="utf-8",
    )
    rc = run_cli(["wake", str(mission)])
    assert rc == 0
    # wake preserved the recorded arguments; it did not invent defaults
    assert recorded["extra"] == ["--poll-interval", "11"]


def test_stop_uses_the_recorded_spine(tmp_path, monkeypatch):
    from hermes_cli.mission import spines

    stopped: dict = {}
    monkeypatch.setattr(
        spines, "stop", lambda store: stopped.update({"root": store.root}) or True
    )
    run_cli(["init", "cli-goal", "--root", str(tmp_path)])
    mission = _mission_dir(tmp_path)
    (mission / "run" / "spine.json").write_text(
        json.dumps(
            {"spine": "tmux", "extra": [], "handle": "x", "mission_dir": str(mission)}
        ),
        encoding="utf-8",
    )
    rc = run_cli(["stop", str(mission)])
    assert rc == 0
    assert stopped["root"] == mission.resolve()


def test_registry_wires_mission():
    from hermes_cli.subcommands._registry import SUBCOMMAND_ENTRIES

    names = {name for entry in SUBCOMMAND_ENTRIES for name in entry.names}
    assert "mission" in names


def test_start_refuses_incompatible_yolo_retune_on_live_session(tmp_path, monkeypatch):
    """yolo is frozen into the session's creation policy: --no-yolo on a
    session created with yolo must be refused, not silently ignored."""
    from hermes_cli.mission import spines
    from hermes_cli.mission.store import MissionStore

    monkeypatch.setattr(
        spines, "start_systemd", lambda store, extra: "hermes-mission-fake.service"
    )
    run_cli(["init", "cli-goal", "--root", str(tmp_path)])
    mission = _mission_dir(tmp_path)
    _fill_goal(mission)
    store = MissionStore(mission)
    # a live session created with yolo enabled
    state = store.load_state()
    state.update({"executor_session": "local-y", "session_yolo": True, "yolo": True})
    store.save_state(state)
    with pytest.raises(SystemExit, match="cannot change a live executor session"):
        run_cli(["start", str(mission), "--no-yolo"])
    # a compatible re-start still works
    assert run_cli(["start", str(mission), "--yolo"]) == 0
