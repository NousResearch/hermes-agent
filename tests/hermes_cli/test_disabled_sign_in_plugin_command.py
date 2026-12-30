"""The auth-gate refusal for a disabled sign-in plugin names the config that disables it, and the command
it prints edits that config even when ``hermes profile use`` made another profile sticky, or the operator's shell
exports the HERMES_HOME of another installation.

The gate and the printed command both run as real processes: the command is typed into ``/bin/sh`` by an
operator with their own environment, with ``hermes`` on PATH being this checkout's CLI. Only the package
worker is replaced: it would download a runtime into each temporary home, so ``_CLI`` commits the selection
the worker was handed to the home that selection names.
"""
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import hermes_yaml as yaml
from tests.plugins.config_backends.stub_plane import StubPlane, remote_env

_POSIX = pytest.mark.platforms("linux", "macos")  # runs the printed line through /bin/sh

_REPO = Path(__file__).resolve().parents[2]
_GATE = """
from hermes_cli.plugins import discover_plugins
discover_plugins()
from hermes_cli import web_server
web_server._configure_auth_gate("0.0.0.0", False, None, None)
print("GATE PASSED")
"""
_CLI = """
from pathlib import Path
import hermes_cli.main as cli
import hermes_yaml as yaml
import pm.client

def commit(*, plugins, **_kwargs):
    chosen = plugins.data
    config = Path(chosen["home"]) / "config.yaml"
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["plugins"] = {"enabled": chosen["enabled"], "disabled": chosen["disabled"]}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")

pm.client.sync_venv = commit
cli.main()
"""
_DISABLED = {"plugins": {"disabled": ["dashboard_auth/nous"]}}

# launch home of the refused process, relative to the operator's HOME
_HOMES = {
    "named": ".hermes/profiles/work",
    "default": ".hermes",
    "custom-root": "team's hermes",
    "named-under-custom-root": "team's hermes/profiles/work",
    "nested-custom-home": ".hermes/team",
    # folders ``-p`` would resolve to another home, or refuse
    "mixed-case-folder": ".hermes/profiles/Alice",
    "folder-named-default": "team's hermes/profiles/default",
    "reserved-folder": ".hermes/profiles/test",
    "shell-text-folder": ".hermes/profiles/my work; exit 3 #$(exit 4)",
}
_DECOY = "other install"  # the installation the operator's shell points at


@pytest.fixture
def operator(tmp_path):
    """HOME with the plugin disabled in every home, and profile ``other`` sticky in every root."""
    user = tmp_path / "user"
    for root in (".hermes", "team's hermes", _DECOY):
        for home in (root, f"{root}/profiles/work", f"{root}/profiles/other"):
            (user / home).mkdir(parents=True)
        (user / root / "active_profile").write_text("other\n", encoding="utf-8")
    for home in _configs(user):
        (user / home).mkdir(exist_ok=True)
        (user / home / "config.yaml").write_text(yaml.safe_dump(_DISABLED), encoding="utf-8")
    shim = tmp_path / "bin" / "hermes"
    shim.parent.mkdir()
    shim.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -c {shlex.quote(_CLI)} "$@"\n', encoding="utf-8")
    shim.chmod(0o755)
    return user


def _configs(user: Path) -> list[str]:
    return [*_HOMES.values(), ".hermes/profiles/other", "team's hermes/profiles/other",
            _DECOY, f"{_DECOY}/profiles/work", f"{_DECOY}/profiles/other"]


def _run(argv, user: Path, **extra) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_")}
    env.update(HOME=str(user), PYTHONPATH=str(_REPO), HERMES_MANAGED_DIR=str(user / "managed"),
               PATH=f"{user.parent / 'bin'}{os.pathsep}{env.get('PATH', '')}", **extra)
    return subprocess.run(argv, env=env, cwd=user, capture_output=True, text=True, timeout=120, check=False)


def _gate(user: Path, home: Path, **extra) -> subprocess.CompletedProcess:
    return _run([sys.executable, "-c", _GATE], user, HERMES_HOME=str(home),
                **{"HERMES_DASHBOARD_OAUTH_CLIENT_ID": "agent:test-instance", **extra})


@_POSIX
@pytest.mark.parametrize(("launch", "shell_home"), [
    *((launch, _DECOY) for launch in _HOMES), ("named", None), ("default", None),
    ("default", f"{_DECOY}/profiles/work")])
def test_the_printed_command_re_enables_the_plugin_in_the_refused_home(operator, launch, shell_home):
    home = operator / _HOMES[launch]
    refused = _gate(operator, home)

    assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
    assert f"plugins.disabled in {home / 'config.yaml'}" in refused.stderr
    command = re.search(r"`([^`]*plugins enable dashboard_auth/nous)`", refused.stderr).group(1)
    before = {name: (operator / name / "config.yaml").read_bytes() for name in _configs(operator)}
    done = _run(["/bin/sh", "-c", command], operator,
                **({"HERMES_HOME": str(operator / shell_home)} if shell_home else {}))

    assert done.returncode == 0, (command, done.stdout, done.stderr)
    changed = [name for name, old in before.items() if (operator / name / "config.yaml").read_bytes() != old]
    assert changed == [_HOMES[launch]], command
    assert "GATE PASSED" in _gate(operator, home).stdout


@_POSIX
@pytest.mark.parametrize("plugin", ["dashboard_auth/nous", "basic"])
def test_a_list_the_administrator_pins_names_their_file_and_no_command(operator, plugin):
    """The profile's own list disables the plugin too, but editing it would change nothing."""
    home, managed = operator / ".hermes/profiles/work", operator / "managed"
    managed.mkdir()
    disabled = {"plugins": {"disabled": [plugin]}}
    (managed / "config.yaml").write_text(yaml.safe_dump(disabled), encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump(disabled | {
        "dashboard": {"basic_auth": {"username": "ops", "password": "example"}} if plugin == "basic" else {}}),
        encoding="utf-8")

    refused = _run([sys.executable, "-c", _GATE], operator, HERMES_HOME=str(home))

    assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
    assert f"plugins.disabled in {managed / 'config.yaml'}" in refused.stderr
    assert "managed by your administrator" in refused.stderr
    assert str(home / "config.yaml") not in refused.stderr
    assert "plugins enable" not in refused.stderr


@_POSIX
@pytest.mark.parametrize("lock", [None, "tenant"])
@pytest.mark.parametrize("plugin", ["dashboard_auth/nous", "basic"])
def test_a_list_from_remote_config_names_it_and_no_command(operator, plugin, lock):
    """The profile's local config.yaml is not read there, and a shell without this deployment's environment would
    edit that file and report success. Following the printed step instead lets the next launch start."""
    home = operator / ".hermes/profiles/work"
    creds = {"dashboard": {"basic_auth": {"username": "ops", "password": "example"}}} if plugin == "basic" else {}
    with StubPlane() as plane:
        env = remote_env(plane) | ({"HERMES_DASHBOARD_OAUTH_CLIENT_ID": ""} if creds else {})
        plane.upper = {"plugins": {"disabled": [plugin]}, **creds}
        plane.upper_locks = [{"path": "plugins.disabled", "level": lock}] if lock else []
        refused = _gate(operator, home, **env)

        assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
        assert "plugins.disabled in Remote Config" in refused.stderr
        assert str(home / "config.yaml") not in refused.stderr
        assert "plugins enable" not in refused.stderr
        assert ("the tenant level of Remote Config" in refused.stderr) == bool(lock)
        assert ("Remote Config (profile 'work' level)" in refused.stderr) == (not lock)

        edited = plane.upper if lock else plane.profile("work")["values"]
        edited["plugins"] = {"disabled": []}
        assert "GATE PASSED" in _gate(operator, home, **env).stdout


_USERNAME, _PASSWORD = "HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD"


@_POSIX
@pytest.mark.parametrize(("stored", "env", "configured"), [
    ({"username": "ops", "password": "example"}, {}, True),
    ({}, {_USERNAME: "ops", _PASSWORD: "example"}, True),
    ({}, {_USERNAME: "ops", f"{_PASSWORD}_HASH": "example"}, True),
    ({"username": "ops"}, {_PASSWORD: "example"}, True),
    ({"username": "ops"}, {_PASSWORD: " "}, False),
    ({}, {_PASSWORD: "example"}, False),
])
def test_the_disabled_password_plugin_hint_is_pinned_too(operator, stored, env, configured):
    """Its credentials may come from config, the environment, or one from each; without both, enabling it
    would not help, so nothing is said."""
    home = operator / ".hermes/profiles/work"
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"disabled": ["basic", "dashboard_auth/nous"]}, "dashboard": {"basic_auth": stored}}),
        encoding="utf-8")

    refused = _gate(operator, home, **env)

    assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
    command = f"`HERMES_HOME={shlex.quote(str(operator / '.hermes'))} hermes -p work plugins enable basic`"
    assert (command in refused.stderr) == configured
    assert ("'basic' dashboard-auth plugin" in refused.stderr) == configured
    assert "example" not in refused.stderr


@_POSIX
def test_the_step_is_a_posix_command_on_a_posix_host():
    from hermes_cli import web_server

    assert web_server._plugin_enable_step("x").startswith("Run `HERMES_HOME=")


@pytest.mark.platforms("windows")
def test_the_step_says_which_windows_shell_the_command_is_for():
    from hermes_cli import web_server

    assert web_server._plugin_enable_step("x").startswith("Run in PowerShell: `& { ")


def test_the_powershell_command_pins_the_root_and_puts_the_session_value_back():
    from hermes_cli.web_server import _command_for_home

    line = _command_for_home(Path("C:/team's hermes/profiles/work"), "plugins enable x", powershell=True)

    pin, restore = line.index("$env:HERMES_HOME='"), line.index("finally { $env:HERMES_HOME = $was }")
    assert line.startswith("& { $was = $env:HERMES_HOME; try { ") and pin < restore
    assert "team''s hermes'; hermes -p work plugins enable x }" in line


def test_the_powershell_command_pins_a_folder_that_is_no_profile_name_itself():
    from hermes_cli.web_server import _command_for_home

    line = _command_for_home(Path("C:/hermes/profiles/it's; exit"), "plugins enable x", powershell=True)

    assert "profiles/it''s; exit'; hermes plugins enable x }" in line.replace("\\", "/")


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("session", [None, "C:\\other install"])
def test_powershell_runs_it_on_the_refused_home_and_keeps_the_session_value(tmp_path, session):
    from hermes_cli.web_server import _command_for_home

    root = tmp_path / "team's hermes"
    line = _command_for_home(root / "profiles" / "work", "plugins enable x", powershell=True)
    script = ("function hermes { [Console]::Out.WriteLine(\"$env:HERMES_HOME|$args\") }; " + line
              + "; [Console]::Out.WriteLine(\"after=$env:HERMES_HOME set=$(Test-Path Env:HERMES_HOME)\")")
    env = {k: v for k, v in os.environ.items() if k.upper() != "HERMES_HOME"} | (
        {"HERMES_HOME": session} if session else {})
    ran = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                         env=env, capture_output=True, text=True, timeout=60, check=True)

    assert ran.stdout.splitlines() == [
        f"{root}|-p work plugins enable x", f"after={session or ''} set={bool(session)}"]
