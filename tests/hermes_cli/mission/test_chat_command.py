"""/mission chat command: the three forms, bootstrap reply, validation, degradation."""

from __future__ import annotations

import sys

import pytest

from hermes_cli.mission import chat_command, spines
from hermes_cli.mission.store import MissionStore


def _fake_spine(monkeypatch, *, systemd_fails=False, daemon_fails=False, tmux_fails=False):
    calls = {"systemd": 0, "daemon": 0, "tmux": 0}

    def _systemd(store, extra):
        calls["systemd"] += 1
        if systemd_fails:
            raise RuntimeError("systemd unavailable")
        return f"hermes-mission-{store.root.name}.service"

    def _daemon(store, extra):
        calls["daemon"] += 1
        if daemon_fails:
            raise RuntimeError("daemon failed")
        return 4242

    def _tmux(store, extra):
        calls["tmux"] += 1
        if tmux_fails:
            raise RuntimeError("tmux failed")
        return f"hermes-mission-{store.root.name}"

    monkeypatch.setattr(spines, "start_systemd", _systemd)
    monkeypatch.setattr(spines, "start_daemon", _daemon)
    monkeypatch.setattr(spines, "start_tmux", _tmux)
    return calls


def test_bootstrap_reply_and_goal_files(tmp_path, monkeypatch):
    calls = _fake_spine(monkeypatch)
    monkeypatch.setattr(chat_command, "_mission_config", dict)
    out = chat_command.run_slash(
        "Build a persistent mission dashboard with tests and docs", root=tmp_path
    )
    lines = out.splitlines()
    assert lines[0].startswith("mission: ")
    assert lines[1].startswith("status: ")
    assert lines[2].startswith("supervisor: ")
    assert lines[3].startswith("watch: tail -f ")
    mission_dir = lines[0].split("mission: ", 1)[1]
    store = MissionStore(chat_command.Path(mission_dir))
    slug = store.root.name.rsplit("_", 1)[1]
    assert slug == "build-a-persistent-mission-dashboard-with-tests"
    assert len(slug) <= chat_command.MAX_SLUG_CHARS
    assert lines[1] == f"status: /missions?mission={store.root.name}"
    assert "hermes-mission-" in lines[2]
    assert calls == {"systemd": 1, "daemon": 0, "tmux": 0}
    # goal.md carries the real goal text and no init placeholder marker
    goal = store.goal.read_text(encoding="utf-8")
    assert "Build a persistent mission dashboard with tests and docs" in goal
    assert store.goal_is_unfilled() is False
    # INBOX.md seeded with the standing rules
    inbox = store.inbox.read_text(encoding="utf-8")
    for rule in chat_command.DEFAULT_STANDING_RULES:
        assert rule in inbox
    assert inbox.startswith("# INBOX (human -> mission; executor acknowledges every entry)")
    # evaluator profile wired as a tunable, executor profile pinned
    state = store.load_state()
    assert state["evaluator_profile"] == "mission-evaluator"
    assert state["profile"]
    assert state["spine"] == "systemd"
    assert store.has_flag("SLEEP") is False


def test_bootstrap_standing_rules_from_config(tmp_path, monkeypatch):
    _fake_spine(monkeypatch)
    monkeypatch.setattr(
        chat_command, "_mission_config", lambda: {"standing_rules": ["Rule one", "Rule two"]}
    )
    out = chat_command.run_slash("Configured standing rules for the demo mission", root=tmp_path)
    store = MissionStore(chat_command.Path(out.splitlines()[0].split("mission: ", 1)[1]))
    inbox = store.inbox.read_text(encoding="utf-8")
    assert "Rule one" in inbox and "Rule two" in inbox
    assert chat_command.DEFAULT_STANDING_RULES[0] not in inbox


def test_bootstrap_spine_config_and_fallback(tmp_path, monkeypatch):
    calls = _fake_spine(monkeypatch, systemd_fails=True)
    monkeypatch.setattr(chat_command, "_mission_config", lambda: {"default_spine": "systemd"})
    out = chat_command.run_slash("Fallback spine mission for the demo run", root=tmp_path)
    assert "daemon pid 4242" in out
    assert calls["systemd"] == 1 and calls["daemon"] == 1 and calls["tmux"] == 0


def test_bootstrap_refuses_when_no_spine_works(tmp_path, monkeypatch):
    _fake_spine(monkeypatch, systemd_fails=True, daemon_fails=True, tmux_fails=True)
    monkeypatch.setattr(chat_command, "_mission_config", dict)
    with pytest.raises(chat_command.MissionCommandError, match="could not start any supervisor spine"):
        chat_command.run_slash("A goal that cannot start any supervisor spine", root=tmp_path)


def test_bootstrap_goal_text_validation(tmp_path):
    assert chat_command.run_slash("") == chat_command.USAGE
    with pytest.raises(chat_command.MissionCommandError, match="too short"):
        chat_command.run_slash("too short", root=tmp_path)
    with pytest.raises(chat_command.MissionCommandError, match="too long"):
        chat_command.run_slash("x" * 2001, root=tmp_path)


def test_status_lists_and_shows_one_mission(tmp_path, monkeypatch):
    _fake_spine(monkeypatch)
    monkeypatch.setattr(chat_command, "_mission_config", dict)
    out = chat_command.run_slash("Listed mission for the status demo", root=tmp_path)
    mission_dir = out.splitlines()[0].split("mission: ", 1)[1]
    listing = chat_command.run_slash("status", root=tmp_path)
    assert "cycle 0" in listing
    assert chat_command.Path(mission_dir).name in listing
    detail = chat_command.run_slash(f"status {chat_command.Path(mission_dir).name}", root=tmp_path)
    assert "mission:  " in detail
    assert "spine:" in detail
    assert "flags:    none" in detail
    assert f"status:   /missions?mission={chat_command.Path(mission_dir).name}" in detail


def test_status_unknown_id_refused(tmp_path):
    with pytest.raises(chat_command.MissionCommandError, match="no mission matches"):
        chat_command.run_slash("status does-not-exist", root=tmp_path)


def test_sleep_by_id_and_by_single_live_mission(tmp_path, monkeypatch):
    _fake_spine(monkeypatch)
    monkeypatch.setattr(chat_command, "_mission_config", dict)
    out = chat_command.run_slash("Mission to put to sleep in the demo", root=tmp_path)
    store = MissionStore(chat_command.Path(out.splitlines()[0].split("mission: ", 1)[1]))
    reply = chat_command.run_slash(f"sleep {store.root.name}", root=tmp_path)
    assert "sleep flag set" in reply
    assert (store.run / "SLEEP").exists()
    store.clear_flag("SLEEP")
    # single live mission (daemon spine says running) -> no-arg sleep targets it
    monkeypatch.setattr(
        "hermes_cli.subcommands.mission._spine_liveness", lambda s: "running"
    )
    reply = chat_command.run_slash("sleep", root=tmp_path)
    assert "sleep flag set" in reply
    assert (store.run / "SLEEP").exists()


def test_sleep_no_arg_refuses_without_one_live_mission(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_cli.subcommands.mission._spine_liveness", lambda s: "not running")
    with pytest.raises(chat_command.MissionCommandError, match="no live mission"):
        chat_command.run_slash("sleep", root=tmp_path)


def test_cli_handler_delegates_and_degrades(monkeypatch, capsys):
    from cli import HermesCLI

    c = HermesCLI.__new__(HermesCLI)
    seen = {}

    def _run(rest, **kwargs):
        seen["rest"] = rest
        return "MISSION-OK"

    monkeypatch.setattr(chat_command, "run_slash", _run)
    c._handle_mission_command("/mission status foo")
    assert seen["rest"] == "status foo"
    assert "MISSION-OK" in capsys.readouterr().out

    monkeypatch.setitem(sys.modules, "hermes_cli.mission.chat_command", None)
    c._handle_mission_command("/mission status")
    out = capsys.readouterr().out
    assert "not available in this build" in out



def test_shared_executor_surface(monkeypatch):
    from hermes_cli.slash_exec import CommandContext, run_execute
    from hermes_cli.commands import resolve_command

    cmd = resolve_command("mission")
    assert cmd is not None and cmd.execute == "mission"
    monkeypatch.setattr(chat_command, "run_slash", lambda rest, **kw: f"EXEC:{rest}")
    reply = run_execute(cmd, CommandContext(surface="gateway", args="status"))
    assert reply is not None and reply.text == "EXEC:status"

    monkeypatch.setitem(sys.modules, "hermes_cli.mission.chat_command", None)
    reply = run_execute(cmd, CommandContext(surface="gateway", args="status"))
    assert reply is not None and "not available in this build" in reply.text


def test_gateway_surface_runs_mission():
    from gateway.session_commands import command_verdict
    from gateway.slash_commands import GatewaySlashCommandsMixin

    assert command_verdict("mission") == "control"
    assert callable(getattr(GatewaySlashCommandsMixin, "_handle_mission_command", None))
