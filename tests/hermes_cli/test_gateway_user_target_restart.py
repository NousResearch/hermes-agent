"""Contract tests for explicit account targeting in gateway restart."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.subcommands.gateway import build_gateway_parser
from tests.fixtures.child_env import hermes_child_env

REPO_ROOT = Path(__file__).resolve().parents[2]


def _gateway_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    noop = lambda _args: None
    build_gateway_parser(
        subparsers,
        cmd_gateway=noop,
        cmd_proxy=noop,
        cmd_gateway_enroll=noop,
    )
    return parser


def test_gateway_restart_accepts_explicit_user_target():
    args = _gateway_parser().parse_args(["gateway", "restart", "--user", "hermes"])

    assert args.user == "hermes"
    assert args.system is False


def test_gateway_restart_user_and_system_scopes_are_mutually_exclusive():
    with pytest.raises(SystemExit) as exited:
        _gateway_parser().parse_args(["gateway", "restart", "--system", "--user", "hermes"])

    assert exited.value.code == 2


@pytest.mark.platforms("linux")
def test_root_user_target_restart_runs_cli_as_requested_account(monkeypatch, tmp_path):
    from hermes_cli import gateway as gw
    from hermes_cli import gateway_user_restart as target

    home = tmp_path / "account-home"
    home.mkdir()
    project = tmp_path / "source"
    project.mkdir()
    account = SimpleNamespace(pw_uid=1001, pw_gid=1002, pw_dir=str(home), pw_shell="/bin/zsh")
    calls = []
    which_calls = []

    monkeypatch.setattr(target, "_lookup_user", lambda name: account)
    monkeypatch.setattr(target, "_explicit_profile_name", lambda: "work")
    monkeypatch.setattr(target.os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        target.shutil,
        "which",
        lambda name, path=None: which_calls.append((name, path)) or ("/usr/bin/setpriv" if name == "setpriv" else None),
    )
    monkeypatch.setattr(target.sys, "executable", "/opt/hermes/bin/python")
    monkeypatch.setattr(
        target.sys,
        "argv",
        ["/opt/hermes/bin/hermes", "gateway", "restart", "--user", "hermes", "--interrupt"],
    )
    monkeypatch.setattr(gw, "PROJECT_ROOT", project)
    monkeypatch.setattr(gw, "is_linux", lambda: True)
    monkeypatch.setattr(gw, "is_termux", lambda: False)
    monkeypatch.setattr(gw, "supports_systemd_services", lambda: True)
    monkeypatch.setattr(
        target.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs)) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-leak")

    assert target.dispatch_user_target_restart(SimpleNamespace(user="hermes")) is True

    command, kwargs = calls[0]
    assert command[:5] == [
        "/usr/bin/setpriv",
        "--reuid=1001",
        "--regid=1002",
        "--init-groups",
        "--no-new-privs",
    ]
    assert command[command.index("--") + 1 :] == [
        "/opt/hermes/bin/python",
        "-m",
        "hermes_cli.main",
        "--profile",
        "work",
        "gateway",
        "restart",
        "--user",
        "hermes",
        "--interrupt",
    ]
    assert kwargs["cwd"] == str(project)
    assert kwargs["env"]["HOME"] == str(home)
    assert kwargs["env"]["HERMES_HOME"] == str(home / ".hermes")
    assert kwargs["env"]["SHELL"] == "/bin/zsh"
    assert kwargs["env"]["PYTHONPATH"] == str(project)
    assert "ANTHROPIC_API_KEY" not in kwargs["env"]
    assert which_calls == [("setpriv", target._SYSTEM_PATH)]
    assert kwargs["timeout"] == 3600


@pytest.mark.platforms("linux")
def test_target_unit_directory_ignores_the_callers_xdg_config_home(monkeypatch, tmp_path):
    from hermes_cli import gateway as gw
    from hermes_cli import gateway_user_restart as target

    caller_config, target_home = tmp_path / "caller-config", tmp_path / "target-home"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(caller_config))
    assert gw.user_systemd_unit_dir() == caller_config / "systemd" / "user"

    env = target._target_environment("hermes", target_home, "/bin/sh", gw)
    for name in list(os.environ):
        monkeypatch.delenv(name)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert gw.user_systemd_unit_dir() == target_home / ".config" / "systemd" / "user"


@pytest.mark.parametrize("flag", ["system", "all", "listener_only"])
def test_user_target_refuses_flags_that_pick_another_target(monkeypatch, capsys, flag):
    from hermes_cli import gateway_user_restart as target

    monkeypatch.setattr(target, "_lookup_user", lambda name: pytest.fail("must refuse before any account lookup"))

    with pytest.raises(SystemExit) as exited:
        target.dispatch_user_target_restart(SimpleNamespace(user="hermes", **{flag: True}))

    assert exited.value.code == 2
    assert "--" + flag.replace("_", "-") in capsys.readouterr().out


def test_listener_replacement_refuses_a_user_target(monkeypatch):
    from hermes_cli import gateway_profile_lifecycle as lifecycle

    monkeypatch.setattr(lifecycle, "owned_gateway_pid", lambda: pytest.fail("must refuse before touching a gateway"))

    with pytest.raises(SystemExit, match="cannot be combined"):
        lifecycle.profile_lifecycle("restart", SimpleNamespace(listener_only=True, user="hermes"))


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("argv, expected", [
    (["gateway", "restart", "--user", "other"], True),
    (["gateway", "restart", "--user=other", "-p", "work"], True),
    (["-p", "work", "gateway", "restart", "--us", "other"], True),
    (["gateway", "restart", "--user", "missing"], True),
    (["gateway", "restart", "--user", "me"], False),
    (["gateway", "restart"], False),
    (["gateway", "restart", "--user"], False),
    (["gateway", "status", "--user", "other"], False),
    (["chat", "-q", "gateway restart --user other"], False),
])
def test_only_a_restart_of_another_account_defers_the_profile(monkeypatch, argv, expected):
    from hermes_cli import gateway_user_restart as target

    uids = {"me": 1001, "other": 1002}
    monkeypatch.setattr(target, "_lookup_user", lambda name: SimpleNamespace(pw_uid=uids[name]))
    monkeypatch.setattr(target.os, "geteuid", lambda: 1001)

    assert target.restarts_another_account(argv) is expected


# Runs hermes_cli.main as ``python -m`` does, with only the OS facts replaced: who the caller is, what
# the account database says, which tools exist, and (for the parent) the exec of the child command.
# The suite's live-system guard cannot see inside a child process, so the driver refuses systemctl itself.
_CLI_DRIVER = """
import json, os, pwd, runpy, shutil, subprocess, sys
from types import SimpleNamespace
def refuse_systemctl(event, args):
    if event == "subprocess.Popen" and "systemctl" in str(args[:2]):
        raise RuntimeError(f"test driver: systemctl must not run: {args[1]}")
sys.addaudithook(refuse_systemctl)
spec = json.loads(sys.argv[1])
real_getpwnam, real_which, real_run = pwd.getpwnam, shutil.which, subprocess.run
account = SimpleNamespace(pw_name="hermes", pw_uid=spec["uid"], pw_gid=1002, pw_dir=spec["home"], pw_shell="/bin/sh")
pwd.getpwnam = lambda name: account if name == "hermes" else real_getpwnam(name)
os.geteuid = lambda: spec["euid"]
tools = {"setpriv": "/usr/bin/setpriv", "systemctl": "/usr/bin/systemctl"}
shutil.which = lambda name, *a, **k: tools.get(name) or real_which(name, *a, **k)
def run(command, *a, **k):
    if command[0] != tools["setpriv"]:
        return real_run(command, *a, **k)
    with open(spec["record"], "w", encoding="utf-8") as out:
        json.dump({"command": command, "env": k["env"]}, out)
    return SimpleNamespace(returncode=0)
subprocess.run = run
import hermes_constants
hermes_constants.is_container = lambda: False
sys.argv = ["hermes", *spec["argv"]]
runpy.run_module("hermes_cli.main", run_name="__main__", alter_sys=True)
"""


def _run_cli(driver: Path, env: dict[str, str], **spec) -> subprocess.CompletedProcess:
    driver.write_text(_CLI_DRIVER, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(driver), json.dumps(spec)],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120, check=False,
    )


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("caller_sticky", [None, "gone"])
def test_target_only_profile_reaches_the_target_account_through_the_real_cli(tmp_path, caller_sticky):
    """``-p work`` exists only under the target account; both halves run the real startup path."""
    caller_home, target_home = tmp_path / "caller", tmp_path / "target"
    (caller_home / ".hermes").mkdir(parents=True)
    if caller_sticky:
        (caller_home / ".hermes" / "active_profile").write_text(caller_sticky, encoding="utf-8")
    work = target_home / ".hermes" / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text("{}\n", encoding="utf-8")
    record, driver = tmp_path / "child.json", tmp_path / "driver.py"
    caller_env = hermes_child_env(
        ("PATH", "LANG", "TZ"), HOME=str(caller_home), HERMES_HOME=str(caller_home / ".hermes"),
        PYTHONPATH=str(REPO_ROOT), XDG_CONFIG_HOME=str(caller_home / "custom-config"))

    parent = _run_cli(driver, caller_env, uid=1002, euid=0, home=str(target_home), record=str(record),
                      argv=["-p", "work", "gateway", "restart", "--user", "hermes"])

    assert parent.returncode == 0, parent.stdout + parent.stderr
    child = json.loads(record.read_text(encoding="utf-8"))
    child_argv = child["command"][child["command"].index("hermes_cli.main") + 1 :]
    assert child_argv == ["--profile", "work", "gateway", "restart", "--user", "hermes"]

    # The child as setpriv would start it: ACCOUNT's uid and exactly the recorded environment. It must
    # find the profile, then refuse because that account has no unit in its own directory.
    entered = _run_cli(driver, hermes_child_env((), **child["env"]), uid=1002, euid=1002,
                       home=str(target_home), record=str(record), argv=child_argv)

    output = entered.stdout + entered.stderr
    assert entered.returncode == 1, output
    assert "does not exist" not in output
    unit = target_home / ".config" / "systemd" / "user" / "hermes-gateway-work.service"
    assert f"No user-scope gateway unit for account hermes: {unit}" in output.replace("\n", " ").replace("  ", " ")


def test_restart_dispatches_user_target_before_current_account_guards(monkeypatch):
    from hermes_cli import gateway as gw
    from hermes_cli import gateway_user_restart as target

    args = SimpleNamespace(user="hermes", system=False, all=False, force=False)
    dispatched = []
    monkeypatch.setattr(target, "dispatch_user_target_restart", lambda value: dispatched.append(value) or True)
    monkeypatch.setattr(gw, "_refuse_from_inside_gateway", lambda *a, **k: pytest.fail("current-account guard ran"))

    gw._cmd_restart(args)

    assert dispatched == [args]


@pytest.mark.platforms("linux")
def test_target_user_reentry_requires_its_own_unit(monkeypatch, tmp_path, capsys):
    from hermes_cli import gateway as gw
    from hermes_cli import gateway_user_restart as target

    account = SimpleNamespace(pw_uid=1001, pw_gid=1002, pw_dir="/home/hermes", pw_shell="/bin/sh")
    unit = tmp_path / "missing.service"
    monkeypatch.setattr(target, "_lookup_user", lambda name: account)
    monkeypatch.setattr(target.os, "geteuid", lambda: 1001)
    monkeypatch.setattr(gw, "is_linux", lambda: True)
    monkeypatch.setattr(gw, "is_termux", lambda: False)
    monkeypatch.setattr(gw, "supports_systemd_services", lambda: True)
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: unit)

    with pytest.raises(SystemExit) as exited:
        target.dispatch_user_target_restart(SimpleNamespace(user="hermes"))

    assert exited.value.code == 1
    output = capsys.readouterr()
    assert "No user-scope gateway unit" in output.out + output.err
    assert "refusing system-scope fallback" in output.out + output.err


@pytest.mark.platforms("linux")
def test_target_user_reentry_with_its_unit_continues_normal_restart(monkeypatch, tmp_path):
    from hermes_cli import gateway as gw
    from hermes_cli import gateway_user_restart as target

    account = SimpleNamespace(pw_uid=1001, pw_gid=1002, pw_dir="/home/hermes", pw_shell="/bin/sh")
    unit = tmp_path / "gateway.service"
    unit.touch()
    monkeypatch.setattr(target, "_lookup_user", lambda name: account)
    monkeypatch.setattr(target.os, "geteuid", lambda: 1001)
    monkeypatch.setattr(gw, "is_linux", lambda: True)
    monkeypatch.setattr(gw, "is_termux", lambda: False)
    monkeypatch.setattr(gw, "supports_systemd_services", lambda: True)
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: unit)

    assert target.dispatch_user_target_restart(SimpleNamespace(user="hermes")) is False


@pytest.mark.platforms("linux")
def test_nonroot_cannot_target_another_account(monkeypatch, capsys):
    from hermes_cli import gateway as gw
    from hermes_cli import gateway_user_restart as target

    account = SimpleNamespace(pw_uid=1002, pw_gid=1002, pw_dir="/home/other", pw_shell="/bin/sh")
    monkeypatch.setattr(target, "_lookup_user", lambda name: account)
    monkeypatch.setattr(target.os, "geteuid", lambda: 1001)
    monkeypatch.setattr(gw, "is_linux", lambda: True)
    monkeypatch.setattr(gw, "is_termux", lambda: False)
    monkeypatch.setattr(gw, "supports_systemd_services", lambda: True)
    monkeypatch.setattr(target.shutil, "which", lambda name, path=None: pytest.fail("must refuse before setpriv lookup"))

    with pytest.raises(SystemExit) as exited:
        target.dispatch_user_target_restart(SimpleNamespace(user="other"))

    assert exited.value.code == 1
    assert "requires root" in capsys.readouterr().out


@pytest.mark.platforms("linux")
def test_root_fails_closed_when_setpriv_is_unavailable(monkeypatch, capsys):
    from hermes_cli import gateway as gw
    from hermes_cli import gateway_user_restart as target

    account = SimpleNamespace(pw_uid=1002, pw_gid=1002, pw_dir="/home/other", pw_shell="/bin/sh")
    monkeypatch.setattr(target, "_lookup_user", lambda name: account)
    monkeypatch.setattr(target.os, "geteuid", lambda: 0)
    monkeypatch.setattr(gw, "is_linux", lambda: True)
    monkeypatch.setattr(gw, "is_termux", lambda: False)
    monkeypatch.setattr(gw, "supports_systemd_services", lambda: True)
    monkeypatch.setattr(target.shutil, "which", lambda name, path=None: None)
    monkeypatch.setattr(target.subprocess, "run", lambda *a, **k: pytest.fail("must not launch without setpriv"))

    with pytest.raises(SystemExit) as exited:
        target.dispatch_user_target_restart(SimpleNamespace(user="other"))

    assert exited.value.code == 1
    assert "no service was changed" in capsys.readouterr().out


@pytest.mark.platforms("linux")
def test_child_timeout_reports_that_service_state_must_be_checked(monkeypatch, capsys):
    from hermes_cli import gateway as gw
    from hermes_cli import gateway_user_restart as target

    account = SimpleNamespace(pw_uid=1002, pw_gid=1002, pw_dir="/home/other", pw_shell="/bin/sh")
    monkeypatch.setattr(target, "_lookup_user", lambda name: account)
    monkeypatch.setattr(target, "_explicit_profile_name", lambda: None)
    monkeypatch.setattr(target.os, "geteuid", lambda: 0)
    monkeypatch.setattr(target.shutil, "which", lambda name, path=None: "/usr/bin/setpriv")
    monkeypatch.setattr(gw, "is_linux", lambda: True)
    monkeypatch.setattr(gw, "is_termux", lambda: False)
    monkeypatch.setattr(gw, "supports_systemd_services", lambda: True)

    def timed_out(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(target.subprocess, "run", timed_out)

    with pytest.raises(SystemExit) as exited:
        target.dispatch_user_target_restart(SimpleNamespace(user="other"))

    assert exited.value.code == 1
    output = capsys.readouterr().out
    assert "timed out" in output
    assert "check service status" in output
