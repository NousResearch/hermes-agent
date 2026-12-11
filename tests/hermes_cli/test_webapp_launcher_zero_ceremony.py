"""``hermes webapp`` opens the Webapp on the first try.

A config that keeps the Webapp off is turned on with the config writer that keeps comments; a gateway
that started before that change restarts once and is asked again; ``--host``/``--port`` save where the
Webapp listens and restart a gateway serving it elsewhere. ``--status``, ``--sign-out`` and
``--build-only`` never change the config, and a config that cannot be judged or written is left as it is.
"""
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from hermes_cli import webapp_launcher as launcher

LINK = "http://127.0.0.1:9120/webapp/launch#ticket=" + "t" * 43
SERVING = {"ok": True, "result": {"state": "serving", "url": "http://127.0.0.1:9120", "reason": None}}
OFF = {"ok": True, "result": {"state": "off", "url": None, "reason": None}}
COMMENTED = "# my settings\nmodel: x  # the model I use\nwebapp:\n  # not yet\n  enabled: false  # flip me\n"


def _args(**overrides) -> Namespace:
    values = {"no_open": False, "status": False, "sign_out": False, "build_only": False,
              "force_build": False, "skip_build": False, "host": None, "port": None}
    values.update(overrides)
    return Namespace(**values)


@pytest.fixture
def world(monkeypatch, tmp_path):
    """The launcher's side effects, recorded; the control socket answers from ``answers`` (a list is
    one answer per call, the last one repeating)."""
    calls: dict = {"build": 0, "ensure": [], "control": [], "opened": [], "restarted": []}
    answers = {"webapp-launch": {"ok": True, "result": {"url": LINK, "private": False, "expires_in_seconds": 60}},
               "webapp-status": OFF,  # a running gateway whose config kept the Webapp off when it started
               "webapp-sign-out": {"ok": True, "result": {"serving": True, "connections_closed": 0}},
               "webapp-reload": {"ok": False, "error": "unknown verb: 'webapp-reload'"}}
    restarts = [None]

    def control(home, verb, params=None):
        calls["control"].append(verb)
        answer = answers[verb]
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def build(args):
        calls["build"] += 1

    monkeypatch.setattr(launcher, "_build", build)
    monkeypatch.setattr(launcher, "_ensure", lambda home: calls["ensure"].append(Path(home)))
    monkeypatch.setattr(launcher, "_control", control)
    monkeypatch.setattr(launcher, "_open", lambda url: calls["opened"].append(url) or True)
    monkeypatch.setattr(launcher, "_restart_gateway",
                        lambda home: calls["restarted"].append(Path(home)) or restarts[0])
    monkeypatch.setattr(launcher, "_gateway_state", lambda home: "ready")
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    monkeypatch.delenv("HERMES_HOSTING", raising=False)
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.yaml").write_text(COMMENTED, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    return {"calls": calls, "answers": answers, "root": root, "config": root / "config.yaml",
            "restarts": restarts, "monkeypatch": monkeypatch}


def _launches(world) -> int:
    return world["calls"]["control"].count("webapp-launch")


def test_a_webapp_turned_off_is_turned_on_keeping_the_config_comments_and_opened(world, capsys):
    assert launcher.cmd_webapp(_args()) == 0
    text = world["config"].read_text(encoding="utf-8")
    # Every comment and key stays where it was; the writer keeps the end-of-line comment's column.
    assert text == COMMENTED.replace("enabled: false  # flip me", "enabled: true   # flip me")
    assert f"Turned the Webapp on in {world['config']}" in capsys.readouterr().out
    assert (world["calls"]["build"], world["calls"]["restarted"], world["calls"]["opened"]) == (1, [], [LINK])


def test_turning_it_on_for_a_named_profile_writes_the_config_of_the_gateway_that_serves_it(world):
    profile = world["root"] / "profiles" / "work"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("model: y\n", encoding="utf-8")
    world["monkeypatch"].setenv("HERMES_HOME", str(profile))
    assert launcher.cmd_webapp(_args()) == 0
    assert "enabled: true" in world["config"].read_text(encoding="utf-8")
    assert (profile / "config.yaml").read_text(encoding="utf-8") == "model: y\n"


def test_a_gateway_running_from_before_the_change_restarts_once_and_the_webapp_opens(world, capsys):
    world["answers"]["webapp-launch"] = [{"ok": False, "error": "RuntimeError: The Webapp is off."},
                                         world["answers"]["webapp-launch"]]
    world["answers"]["webapp-status"] = [OFF, OFF, SERVING]  # before the write, at the launch, restarted
    assert launcher.cmd_webapp(_args()) == 0
    out = capsys.readouterr().out
    assert "Restarting it to serve the Webapp" in out and launcher.STARTED_BEFORE_ON not in out
    assert world["calls"]["restarted"] == [world["root"]]
    assert _launches(world) == 2 and world["calls"]["opened"] == [LINK]


def test_a_restart_that_fails_falls_back_to_asking_for_it(world, capsys):
    world["restarts"][0] = "gateway service is not installed"
    world["answers"]["webapp-launch"] = {"ok": False, "error": "RuntimeError: The Webapp is off."}
    world["answers"]["webapp-status"] = OFF
    assert launcher.cmd_webapp(_args()) == 1
    out = capsys.readouterr().out
    assert "gateway service is not installed" in out and launcher.STARTED_BEFORE_ON in out
    assert len(world["calls"]["restarted"]) == 1 and _launches(world) == 1 and world["calls"]["opened"] == []


def test_a_gateway_still_off_after_its_restart_is_not_restarted_again(world, capsys):
    world["answers"]["webapp-launch"] = {"ok": False, "error": "RuntimeError: The Webapp is off."}
    world["answers"]["webapp-status"] = OFF
    assert launcher.cmd_webapp(_args()) == 1
    assert len(world["calls"]["restarted"]) == 1 and _launches(world) == 2
    assert launcher.STARTED_BEFORE_ON in capsys.readouterr().out


@pytest.mark.parametrize("action", [{"status": True}, {"sign_out": True}, {"build_only": True}])
def test_status_sign_out_and_build_only_never_change_the_config(world, action):
    world["answers"]["webapp-status"] = OFF
    launcher.cmd_webapp(_args(**action))
    assert world["config"].read_text(encoding="utf-8") == COMMENTED
    assert (world["calls"]["restarted"], _launches(world)) == ([], 0)


@pytest.mark.parametrize("action", [{"status": True}, {"sign_out": True}, {"build_only": True}])
def test_host_and_port_apply_only_when_opening_the_webapp(world, capsys, action):
    assert launcher.cmd_webapp(_args(port=9200, **action)) == 2
    assert "--host and --port apply only when opening the Webapp" in capsys.readouterr().err
    assert world["config"].read_text(encoding="utf-8") == COMMENTED


@pytest.mark.parametrize(("config", "expected"), [
    ("webapp: [1, 2]\n", "must be a mapping"),
    ("webapp:\n  enabled: false\n  host: hermes.example.net\n", "webapp.host"),
    ("webapp: {enabled: false\n", "has a formatting error"),
])
def test_a_config_that_would_still_keep_it_off_is_left_as_it_is(world, capsys, config, expected):
    world["config"].write_text(config, encoding="utf-8")
    assert launcher.cmd_webapp(_args()) == 1
    assert expected in capsys.readouterr().out
    assert world["config"].read_text(encoding="utf-8") == config
    assert (world["calls"]["build"], world["calls"]["ensure"]) == (0, [])


def test_a_config_that_cannot_be_written_is_reported_and_left_as_it_is(world, capsys):
    """Hermes keeps its home user-only (0700), so a refused write is simulated at the file write."""
    from utils import files

    def refuse(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    world["monkeypatch"].setattr(files, "_atomic_write", refuse)
    assert launcher.cmd_webapp(_args()) == 1
    assert f"Could not save the Webapp settings in {world['config']}" in capsys.readouterr().out
    assert world["config"].read_text(encoding="utf-8") == COMMENTED
    assert (world["calls"]["ensure"], world["calls"]["opened"]) == ([], [])


def test_hermes_cloud_config_is_not_changed(world, capsys):
    world["monkeypatch"].setenv("HERMES_HOSTING", "nous_cloud")
    assert launcher.cmd_webapp(_args()) == 1
    assert "Hermes Cloud" in capsys.readouterr().out
    assert world["config"].read_text(encoding="utf-8") == COMMENTED


def test_a_webapp_turned_off_while_still_served_is_not_turned_back_on(world, capsys):
    world["answers"]["webapp-status"] = SERVING
    assert launcher.cmd_webapp(_args()) == 1
    assert launcher.RESTART_COMMAND in capsys.readouterr().out
    assert world["config"].read_text(encoding="utf-8") == COMMENTED


def test_a_new_port_is_saved_and_a_gateway_serving_the_old_one_restarts_once(world, capsys):
    world["config"].write_text("webapp:\n  enabled: true  # on\n", encoding="utf-8")
    moved = {"ok": True, "result": {"state": "serving", "url": "http://127.0.0.1:9200", "reason": None}}
    world["answers"]["webapp-status"] = [SERVING, moved]
    assert launcher.cmd_webapp(_args(port=9200)) == 0
    assert world["config"].read_text(encoding="utf-8") == "webapp:\n  enabled: true  # on\n  port: 9200\n"
    out = capsys.readouterr().out
    assert "Set webapp.port: 9200" in out and "Restarting it to apply them" in out
    assert world["calls"]["restarted"] == [world["root"]] and world["calls"]["opened"] == [LINK]
    # Attached again after the restart: the detached replacement may still be coming up.
    assert world["calls"]["ensure"] == [world["root"], world["root"]]


def test_a_moved_address_never_restarts_a_second_time(world, capsys):
    """The restart for a saved address is the run's one restart, even when the gateway it brings back
    still reports the Webapp off."""
    world["config"].write_text("webapp:\n  enabled: true\n", encoding="utf-8")
    world["answers"]["webapp-launch"] = {"ok": False, "error": "RuntimeError: The Webapp is off."}
    assert launcher.cmd_webapp(_args(port=9200)) == 1
    assert len(world["calls"]["restarted"]) == 1
    assert launcher.STARTED_BEFORE_ON in capsys.readouterr().out


def test_the_address_already_served_is_not_rewritten_or_restarted(world):
    world["config"].write_text("webapp:\n  enabled: true\n", encoding="utf-8")
    world["answers"]["webapp-status"] = SERVING
    assert launcher.cmd_webapp(_args(host="127.0.0.1", port=9120)) == 0
    assert world["config"].read_text(encoding="utf-8") == "webapp:\n  enabled: true\n"
    assert world["calls"]["restarted"] == [] and world["calls"]["opened"] == [LINK]


def test_a_new_address_whose_restart_fails_asks_for_it_and_opens_nothing(world, capsys):
    world["config"].write_text("webapp:\n  enabled: true\n", encoding="utf-8")
    world["answers"]["webapp-status"] = SERVING
    world["restarts"][0] = "Refusing to restart: 1 chat is still running"
    assert launcher.cmd_webapp(_args(port=9200)) == 1
    out = capsys.readouterr().out
    assert "1 chat is still running" in out and "Run hermes -p default gateway restart" in out
    assert _launches(world) == 0 and world["calls"]["opened"] == []


def test_a_failed_restart_names_the_profile_whose_gateway_it_was(world, capsys):
    """A standalone profile runs its own gateway: a bare ``hermes gateway restart`` follows the sticky
    profile to another one, so the hint names the profile the automatic restart targeted."""
    work = world["root"] / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text("gateway:\n  standalone: true\nwebapp:\n  enabled: true\n", encoding="utf-8")
    world["monkeypatch"].setenv("HERMES_HOME", str(work))
    world["answers"]["webapp-status"] = SERVING
    world["restarts"][0] = "Refusing to restart: 1 chat is still running"
    assert launcher.cmd_webapp(_args(port=9200)) == 1
    assert world["calls"]["restarted"] == [work]
    assert "Run hermes -p work gateway restart to serve the Webapp" in capsys.readouterr().out


def test_a_bind_beyond_this_machine_keeps_the_sign_in_gate(world, capsys):
    """--host 0.0.0.0 is saved as asked, but the command never opens a sign-in-free link for it: the
    gateway's own gate refuses it without a sign-in provider, and the command says so."""
    from hermes_cli.web_server_boundary import should_require_auth
    assert should_require_auth("0.0.0.0")
    world["config"].write_text("webapp:\n  enabled: true\n", encoding="utf-8")
    reason = "Dashboard sign-in is required on 0.0.0.0 but no sign-in provider is registered"
    world["answers"]["webapp-status"] = [SERVING,
                                         {"ok": True, "result": {"state": "unavailable", "url": None, "reason": reason}}]
    world["answers"]["webapp-launch"] = {"ok": False, "error": f"RuntimeError: The Webapp is unavailable: {reason}"}
    assert launcher.cmd_webapp(_args(host="0.0.0.0")) == 1
    out = capsys.readouterr().out
    assert "host: 0.0.0.0" in world["config"].read_text(encoding="utf-8")
    assert ("only behind sign-in" in out and "hermes webapp register" in out
            and "hermes webapp password" in out and reason in out)
    assert world["calls"]["opened"] == []


@pytest.mark.parametrize(("flags", "expected"), [
    ({"host": "hermes.example.net"}, "--host must be"),
    ({"port": 70000}, "--port must be a port number"),
    ({"port": 0}, "--port must be a port number"),
])
def test_an_invalid_host_or_port_is_refused_before_anything_changes(world, capsys, flags, expected):
    assert launcher.cmd_webapp(_args(**flags)) == 1
    assert expected in capsys.readouterr().out
    assert world["config"].read_text(encoding="utf-8") == COMMENTED
    assert (world["calls"]["build"], world["calls"]["ensure"]) == (0, [])


def test_the_parser_takes_host_and_port():
    import argparse
    from hermes_cli.subcommands.webapp import build_webapp_parser
    parser = argparse.ArgumentParser()
    build_webapp_parser(parser.add_subparsers(), cmd_webapp=lambda args: None)
    args = parser.parse_args(["webapp", "--host", "::1", "--port", "9200"])
    assert (args.host, args.port) == ("::1", 9200)
    with pytest.raises(SystemExit):
        parser.parse_args(["webapp", "--port", "web"])


def test_the_restart_runs_the_gateway_restart_command_without_input_and_reports_why_it_failed(monkeypatch, tmp_path):
    seen = []

    def run(command, **kwargs):
        seen.append((command, kwargs))
        return subprocess.CompletedProcess(command, 1, stdout="Stopping...\n", stderr="Refusing: chats are live\n")

    monkeypatch.setattr(launcher.subprocess, "run", run)
    assert launcher._restart_gateway(tmp_path) == "Refusing: chats are live"
    command, kwargs = seen[0]
    # --detach: a gateway started by hand is replaced in the background, never run in this piped child.
    assert command[-3:] == ["gateway", "restart", "--detach"]
    assert kwargs["stdin"] is subprocess.DEVNULL and kwargs["timeout"] == launcher._RESTART_TIMEOUT_SECONDS

    def slow(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(launcher.subprocess, "run", slow)
    assert "did not finish" in launcher._restart_gateway(tmp_path)
    monkeypatch.setattr(launcher.subprocess, "run",
                        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "", ""))
    assert launcher._restart_gateway(tmp_path) is None


@pytest.mark.parametrize("profile", [None, "work"])
def test_the_restart_names_the_gateway_homes_profile_and_runs_in_that_home(monkeypatch, tmp_path, profile):
    """``-p default`` for the root: without it the child follows a sticky ``hermes profile use`` and
    restarts another profile's gateway. The child runs in the gateway's home either way."""
    root = tmp_path / ".hermes"
    target = root / "profiles" / profile if profile else root
    target.mkdir(parents=True)
    (target / "config.yaml").write_text("model: x\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    seen = []
    monkeypatch.setattr(launcher.subprocess, "run",
                        lambda command, **kwargs: seen.append((command, kwargs))
                        or subprocess.CompletedProcess(command, 0, "", ""))
    assert launcher._restart_gateway(target) is None
    command, kwargs = seen[0]
    assert command[-5:] == ["-p", profile or "default", "gateway", "restart", "--detach"]
    assert kwargs["env"]["HERMES_HOME"] == str(target)


@pytest.mark.parametrize("profile", [None, "work"])
def test_the_restart_keeps_the_launch_dashboard_login_name_for_the_launch_gateway_only(
        monkeypatch, tmp_path, profile):
    """The restart command starts the replacement gateway from its own env, so a login name only the
    launch env holds (its ``password_hash`` in config.yaml) must reach it, or that gateway comes up
    without password sign-in. A routed profile's gateway never gets the launch profile's login."""
    root = tmp_path / ".hermes"
    target = root / "profiles" / profile if profile else root
    target.mkdir(parents=True)
    (target / "config.yaml").write_text("model: x\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "operator")
    seen = []
    monkeypatch.setattr(launcher.subprocess, "run",
                        lambda command, **kwargs: seen.append(kwargs["env"])
                        or subprocess.CompletedProcess(command, 0, "", ""))
    assert launcher._restart_gateway(target) is None
    assert seen[0].get("HERMES_DASHBOARD_BASIC_AUTH_USERNAME") == (None if profile else "operator")


@pytest.mark.parametrize(("saved", "asked"), [
    ("127.0.0.1", "0.0.0.0"), ("0.0.0.0", "127.0.0.1"), ("127.0.0.1", "::1"), ("127.0.0.1", "localhost"),
    ("127.0.0.1", "::"),
])
def test_a_new_host_on_the_same_port_restarts_the_running_gateway_once(world, capsys, saved, asked):
    """The status a gateway reports names no loopback or wildcard bind, so it cannot show the move:
    a host this run saved restarts the running gateway, locking a wildcard bind back down included."""
    world["config"].write_text(f"webapp:\n  enabled: true\n  host: '{saved}'\n", encoding="utf-8")
    world["answers"]["webapp-status"] = SERVING
    assert launcher.cmd_webapp(_args(host=asked)) == 0
    assert world["calls"]["restarted"] == [world["root"]]
    assert "Restarting it to apply them" in capsys.readouterr().out


def test_a_new_host_with_no_gateway_running_starts_one_without_a_restart(world):
    world["config"].write_text("webapp:\n  enabled: true\n", encoding="utf-8")
    world["monkeypatch"].setattr(launcher, "_gateway_state", lambda home: "absent")
    assert launcher.cmd_webapp(_args(host="::1")) == 0
    assert world["calls"]["restarted"] == [] and world["calls"]["opened"] == [LINK]


@pytest.mark.parametrize(("config", "flags", "reason"), [
    ("webapp:\n  enabled: true\n", {"port": 9200}, "could not listen on 127.0.0.1:9120 (Address already in use)"),
    ("webapp:\n  enabled: true\n  host: 0.0.0.0\n", {"host": "127.0.0.1"},
     "Dashboard sign-in is required on 0.0.0.0 but no sign-in provider is registered"),
])
def test_a_host_or_port_that_fixes_an_unavailable_webapp_restarts_onto_it(world, config, flags, reason):
    """A port in use, or a wildcard bind refused for want of sign-in rolled back to loopback: the
    running gateway restarts once onto the saved fix and is asked again."""
    world["config"].write_text(config, encoding="utf-8")
    unavailable = {"ok": True, "result": {"state": "unavailable", "url": None, "reason": reason}}
    world["answers"]["webapp-status"] = [unavailable, SERVING]
    assert launcher.cmd_webapp(_args(**flags)) == 0
    assert world["calls"]["restarted"] == [world["root"]]
    assert _launches(world) == 1 and world["calls"]["opened"] == [LINK]


def test_ignore_user_config_refuses_before_building(world, capsys):
    world["monkeypatch"].setenv("HERMES_IGNORE_USER_CONFIG", "1")
    assert launcher.cmd_webapp(_args()) == 1
    assert "ignored in this run" in capsys.readouterr().out
    assert world["config"].read_text(encoding="utf-8") == COMMENTED
    assert (world["calls"]["build"], world["calls"]["ensure"]) == (0, [])


def _serving(url: str, bind_host: str) -> dict:
    return {"ok": True, "result": {"state": "serving", "url": url, "reason": None, "bind_host": bind_host}}


@pytest.mark.parametrize(("config", "flags", "before", "after"), [
    ("webapp:\n  enabled: true\n", {"port": 9200},
     _serving("http://127.0.0.1:9120", "127.0.0.1"), _serving("http://127.0.0.1:9200", "127.0.0.1")),
    ("webapp:\n  enabled: true\n  host: 0.0.0.0\n", {"host": "127.0.0.1"},
     _serving("http://127.0.0.1:9120", "0.0.0.0"), _serving("http://127.0.0.1:9120", "127.0.0.1")),
])
def test_a_run_after_a_failed_restart_still_restarts_onto_the_saved_address(world, config, flags, before, after):
    """The first run saves the new address and its restart fails; the config then already matches the
    flag, so the second, identical run saves nothing, but the gateway still serves the old address
    (``bind_host``/port): it restarts once onto the saved one and opens it."""
    world["config"].write_text(config, encoding="utf-8")
    world["restarts"][0] = "Refusing to restart: 1 chat is still running"
    world["answers"]["webapp-status"] = before
    assert launcher.cmd_webapp(_args(**flags)) == 1
    saved = world["config"].read_text(encoding="utf-8")
    assert saved != config and world["calls"]["opened"] == []
    world["restarts"][0] = None
    world["answers"]["webapp-status"] = [before, after]
    assert launcher.cmd_webapp(_args(**flags)) == 0
    assert world["config"].read_text(encoding="utf-8") == saved
    assert world["calls"]["restarted"] == [world["root"], world["root"]]
    assert world["calls"]["opened"] == [LINK]


def test_a_run_after_a_failed_restart_restarts_a_webapp_left_unavailable(world):
    world["config"].write_text("webapp:\n  enabled: true\n  port: 9200\n", encoding="utf-8")
    reason = "could not listen on 127.0.0.1:9120 (Address already in use)"
    world["answers"]["webapp-status"] = [
        {"ok": True, "result": {"state": "unavailable", "url": None, "reason": reason}},
        _serving("http://127.0.0.1:9200", "127.0.0.1")]
    assert launcher.cmd_webapp(_args(port=9200)) == 0
    assert world["calls"]["restarted"] == [world["root"]] and world["calls"]["opened"] == [LINK]


def test_a_matching_gateway_is_not_restarted_when_the_flags_match_the_config(world):
    world["config"].write_text("webapp:\n  enabled: true\n  host: 0.0.0.0\n", encoding="utf-8")
    world["answers"]["webapp-status"] = _serving("http://127.0.0.1:9120", "0.0.0.0")
    assert launcher.cmd_webapp(_args(host="0.0.0.0", port=9120)) == 0
    assert world["calls"]["restarted"] == []


def test_enabled_host_and_port_are_saved_in_one_write_keeping_comments(world):
    from utils import files
    writes = []
    real = files._atomic_write
    world["monkeypatch"].setattr(files, "_atomic_write", lambda *a, **k: writes.append(a[0]) or real(*a, **k))
    world["answers"]["webapp-status"] = {"ok": True, "result": {"state": "stopped", "url": None, "reason": None}}
    assert launcher.cmd_webapp(_args(host="::1", port=9200)) == 0
    text = world["config"].read_text(encoding="utf-8")
    assert len(writes) == 1
    for kept in ("# my settings", "# the model I use", "# not yet", "# flip me"):
        assert kept in text
    from gateway.webapp_listener import webapp_settings
    settings = webapp_settings(world["root"])
    assert (settings.enabled, settings.host, settings.port) == (True, "::1", 9200)


def test_a_write_that_fails_leaves_no_partial_settings(world, capsys):
    """The disk fills as the port is written: a key-by-key save would already have written enabled and
    host; the one write fails whole, so the file is as it was."""
    import io

    from utils import files
    real = files._atomic_write

    def fail_on_port(path, write, *args, **kwargs):
        text = io.StringIO()
        write(text)
        if "9200" in text.getvalue():
            raise OSError(28, "No space left on device", str(path))
        return real(path, write, *args, **kwargs)

    world["monkeypatch"].setattr(files, "_atomic_write", fail_on_port)
    assert launcher.cmd_webapp(_args(host="::1", port=9200)) == 1
    assert "Could not save the Webapp settings" in capsys.readouterr().out
    assert world["config"].read_text(encoding="utf-8") == COMMENTED
    assert (world["calls"]["ensure"], world["calls"]["opened"]) == ([], [])


def _pin(world, tmp_path, pinned: str) -> None:
    """The administrator's managed scope pins *pinned* (a config.yaml text)."""
    from hermes_cli import managed_scope
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(pinned, encoding="utf-8")
    world["monkeypatch"].setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()


@pytest.mark.parametrize(("pinned", "config", "flags", "key"), [
    ("webapp:\n  port: 9120\n", "webapp:\n  enabled: true\n", {"port": 9200}, "webapp.port"),
    ("webapp:\n  enabled: false\n", COMMENTED, {}, "webapp.enabled"),
])
def test_a_setting_the_administrator_manages_is_left_as_it_is(world, capsys, tmp_path, pinned, config, flags, key):
    """The managed scope wins over config.yaml at load, so a value written under it never takes effect:
    the command says so, and writes, builds and restarts nothing."""
    _pin(world, tmp_path, pinned)
    world["config"].write_text(config, encoding="utf-8")
    assert launcher.cmd_webapp(_args(**flags)) == 1
    assert f"{key} is managed by your administrator" in capsys.readouterr().out
    assert world["config"].read_text(encoding="utf-8") == config
    assert (world["calls"]["build"], world["calls"]["restarted"]) == (0, [])


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize(("pinned", "config", "flags"), [
    ("webapp:\n  enabled: true\n", "model: x\n", {}),
    ("webapp:\n  port: 9200\n", "webapp:\n  enabled: true\n", {"port": 9200}),
])
def test_what_the_administrator_already_sets_opens_without_a_write_or_restart(world, tmp_path, profile, pinned,
                                                                              config, flags):
    """The gateway serves what the managed scope pins, so a run that asks for the same (including
    ``hermes -p <profile> webapp`` for a profile the default gateway serves) just opens it."""
    _pin(world, tmp_path, pinned)
    world["config"].write_text(config, encoding="utf-8")
    if profile:
        work = world["root"] / "profiles" / "work"
        work.mkdir(parents=True)
        (work / "config.yaml").write_text("model: y\n", encoding="utf-8")
        world["monkeypatch"].setenv("HERMES_HOME", str(work))
    world["answers"]["webapp-status"] = _serving("http://127.0.0.1:9200" if flags else "http://127.0.0.1:9120",
                                                 "127.0.0.1")
    assert launcher.cmd_webapp(_args(**flags)) == 0
    assert world["config"].read_text(encoding="utf-8") == config
    assert world["calls"]["restarted"] == [] and world["calls"]["opened"] == [LINK]
