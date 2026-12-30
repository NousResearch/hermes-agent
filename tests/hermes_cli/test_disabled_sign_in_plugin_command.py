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


_UNRELATED = ["disk-cleanup", "unrelated-secret", "nous-extra"]
_BASIC_AUTH = {"dashboard": {"basic_auth": {"username": "ops", "password": "example"}}}
# provider -> (config it needs, spellings of it in ``plugins.disabled``)
_SPELLINGS = [
    ("nous", ["nous"]), ("nous", ["dashboard_auth/nous", "nous"]),
    ("basic", ["dashboard_auth/basic"]), ("basic", ["dashboard_auth/basic", "basic"]),
]


def _install_separate(home: Path, folder: str, name: str) -> None:
    """A user plugin of its own, in ``plugins.enabled``, that says so when it loads."""
    plugin = home / "plugins" / folder
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: 0.1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text("def register(ctx):\n    print('SEPARATE LOADED')\n", encoding="utf-8")


def _launch(user: Path, home: Path, provider: str, **env) -> subprocess.CompletedProcess:
    return _gate(user, home, **env, **({"HERMES_DASHBOARD_OAUTH_CLIENT_ID": ""} if provider == "basic" else {}))


def _named(stderr: str, instruction: str) -> list[str]:
    """The quoted entries in the one printed line that matches *instruction*."""
    (phrase,) = re.findall(instruction, stderr)
    return re.findall(r"'([^']+)'", phrase)


@_POSIX
@pytest.mark.parametrize(("provider", "spellings"), _SPELLINGS)
def test_a_list_the_administrator_pins_names_their_file_and_no_command(operator, provider, spellings):
    """The profile's own list disables the plugin too, but editing it would change nothing."""
    home, managed = operator / ".hermes/profiles/work", operator / "managed/config.yaml"
    managed.parent.mkdir()
    listed = [_UNRELATED[0], *spellings, *_UNRELATED[1:]]
    managed.write_text(yaml.safe_dump({"plugins": {"disabled": listed}}), encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"disabled": ["dashboard_auth/nous", "dashboard_auth/basic"]}}
        | (_BASIC_AUTH if provider == "basic" else {})), encoding="utf-8")

    refused = _launch(operator, home, provider)

    assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
    assert f"plugins.disabled in {managed}" in refused.stderr
    assert "managed by your administrator" in refused.stderr
    assert str(home / "config.yaml") not in refused.stderr
    assert "plugins enable" not in refused.stderr
    named = _named(refused.stderr, r"They need to remove (.+) from that list")
    assert named == sorted(spellings)
    assert not any(entry in refused.stderr for entry in _UNRELATED)

    left = [entry for entry in listed if entry not in named]
    managed.write_text(yaml.safe_dump({"plugins": {"disabled": left}}), encoding="utf-8")
    assert left == _UNRELATED
    assert "GATE PASSED" in _launch(operator, home, provider).stdout


@_POSIX
@pytest.mark.parametrize(("inherited", "lock"), [(False, None), (True, None), (True, "tenant")])
@pytest.mark.parametrize(("provider", "spellings"), _SPELLINGS)
def test_a_list_from_remote_config_names_its_entries_and_no_command(operator, provider, spellings, inherited, lock):
    """The profile's local config.yaml is not read there, and a shell without this deployment's environment would
    edit that file and report success. Removing only the named entries instead lets the next launch start."""
    home = operator / ".hermes/profiles/work"
    listed = [_UNRELATED[0], *spellings, *_UNRELATED[1:]]
    with StubPlane() as plane:
        plane.upper = dict(_BASIC_AUTH) if provider == "basic" else {}
        (plane.upper if inherited else plane.profile("work")["values"])["plugins"] = {"disabled": listed}
        plane.upper_locks = [{"path": "plugins.disabled", "level": lock}] if lock else []
        refused = _launch(operator, home, provider, **remote_env(plane))

        assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
        assert "plugins.disabled in Remote Config" in refused.stderr
        assert str(home / "config.yaml") not in refused.stderr
        assert "plugins enable" not in refused.stderr
        where = "the tenant level of Remote Config" if lock else "Remote Config (profile 'work' level)"
        named = _named(refused.stderr, rf"Set plugins\.disabled to its current entries without (.+) at {re.escape(where)}")
        assert named == sorted(spellings)
        assert not any(entry in refused.stderr for entry in _UNRELATED)

        left = [entry for entry in listed if entry not in named]
        (plane.upper if lock else plane.profile("work")["values"])["plugins"] = {"disabled": left}
        assert left == _UNRELATED
        assert "GATE PASSED" in _launch(operator, home, provider, **remote_env(plane)).stdout


@_POSIX
def test_an_entry_that_names_another_installed_plugin_is_not_the_reason(operator):
    """``nous`` is then that plugin's own key, so the loader never reads it as the bundled provider."""
    home = operator / ".hermes/profiles/work"
    _install_separate(home, "nous", "nous")
    with StubPlane() as plane:
        values = plane.profile("work")["values"]
        values["plugins"] = {"disabled": ["nous", "dashboard_auth/nous"]}
        refused = _gate(operator, home, **remote_env(plane))

        assert _named(refused.stderr, r"current entries without (.+) at Remote") == ["dashboard_auth/nous"]
        values["plugins"] = {"disabled": ["nous"]}
        assert "GATE PASSED" in _gate(operator, home, **remote_env(plane)).stdout


@_POSIX
@pytest.mark.parametrize(("provider", "spellings"), _SPELLINGS[1::2])
def test_the_local_file_line_names_its_entries_and_the_command_clears_them_all(operator, provider, spellings):
    home = operator / ".hermes/profiles/work"
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"disabled": ["disk-cleanup", *spellings]}} | (_BASIC_AUTH if provider == "basic" else {})),
        encoding="utf-8")

    refused = _launch(operator, home, provider)

    assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
    assert _named(refused.stderr, r"turned off by (.+) in plugins\.disabled") == sorted(spellings)
    done = _run(["/bin/sh", "-c", re.search(r"Run `([^`]+)`", refused.stderr).group(1)], operator)
    assert done.returncode == 0, (done.stdout, done.stderr)
    assert yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["plugins"]["disabled"] == ["disk-cleanup"]
    assert "GATE PASSED" in _launch(operator, home, provider).stdout


_SIGN_IN_ENV = {
    "nous": {"HERMES_DASHBOARD_OAUTH_CLIENT_ID": "agent:test-instance"},
    "basic": {"HERMES_DASHBOARD_BASIC_AUTH_USERNAME": "ops", "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD": "example"},
    "self_hosted": {"HERMES_DASHBOARD_OIDC_ISSUER": "https://idp.example.invalid",
                    "HERMES_DASHBOARD_OIDC_CLIENT_ID": "example"},
    "session_token": {"HERMES_DASHBOARD_SESSION_TOKEN": "example-" * 6},
}


def _refusal(refused: subprocess.CompletedProcess) -> str:
    """The gate's own message, without what the loader logs about the lists before it."""
    return refused.stderr[refused.stderr.index("Refusing to bind"):]


def _relaunch(user: Path, home: Path, provider: str) -> subprocess.CompletedProcess:
    return _gate(user, home, **{"HERMES_DASHBOARD_OAUTH_CLIENT_ID": "", **_SIGN_IN_ENV[provider]})


def _write_lists(home: Path, enabled: list[str], disabled: list[str]) -> None:
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": enabled, "disabled": disabled}}), encoding="utf-8")


@_POSIX
@pytest.mark.parametrize(("provider", "folder", "name", "bare"), [
    ("nous", "nous", "nous", "nous"),
    ("basic", "basic", "basic", "basic"),
    ("self_hosted", "self-hosted", "self-hosted", "self-hosted"),
    ("self_hosted", "self_hosted", "self_hosted", "self_hosted"),
    ("session_token", "session_token", "session_token", "session_token"),
    ("session_token", None, None, "session_token"),  # names nothing the loader knows: not ours to clear
])
def test_an_entry_the_command_would_clear_for_another_plugin_gets_a_file_edit(operator, provider, folder, name, bare):
    """``plugins enable`` drops every spelling of the plugin, also one the loader gives to another plugin."""
    home, key = operator / ".hermes/profiles/work", f"dashboard_auth/{provider}"
    if folder:
        _install_separate(home, folder, name)
    enabled, listed = ([name] if name else []), ["disk-cleanup", bare, key]
    _write_lists(home, enabled, listed)

    refused = _relaunch(operator, home, provider)

    assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
    assert "plugins enable" not in refused.stderr
    named = _named(refused.stderr, rf"In {re.escape(str(home / 'config.yaml'))}, remove (.+) from plugins\.disabled")
    assert named == [key]
    assert "disk-cleanup" not in refused.stderr and "Add " not in refused.stderr

    _write_lists(home, enabled, [entry for entry in listed if entry not in named])
    passed = _relaunch(operator, home, provider)
    assert "GATE PASSED" in passed.stdout, passed.stderr
    assert "SEPARATE LOADED" not in passed.stdout


@_POSIX
@pytest.mark.parametrize("provider", ["nous", "basic"])
def test_the_command_names_the_bundled_plugin_when_another_has_its_short_name(operator, provider):
    """Nothing lists the other plugin, so the command is safe, but only with the bundled plugin's own key."""
    home, key = operator / ".hermes/profiles/work", f"dashboard_auth/{provider}"
    _install_separate(home, provider, provider)
    _write_lists(home, [], ["disk-cleanup", key])

    refused = _relaunch(operator, home, provider)
    done = _run(["/bin/sh", "-c", re.search(r"Run `([^`]+)`", refused.stderr).group(1)], operator)

    assert done.returncode == 0, (done.stdout, done.stderr)
    plugins = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["plugins"]
    assert plugins == {"enabled": [key], "disabled": ["disk-cleanup"]}
    passed = _relaunch(operator, home, provider)
    assert "GATE PASSED" in passed.stdout and "SEPARATE LOADED" not in passed.stdout


@_POSIX
@pytest.mark.parametrize("source", ["local", "remote profile", "remote inherited", "remote locked", "administrator"])
@pytest.mark.parametrize(("provider", "spellings"), [("nous", ["nous"]), ("basic", ["dashboard_auth/basic", "basic"])])
def test_an_entry_shared_with_other_plugins_is_replaced_in_one_save(operator, provider, spellings, source):
    """Nested plugins may declare the same manifest name, and the loader reads the one entry as all of them.
    The first save the hint asks for must already keep them off: the operator restarts after it."""
    home, managed = operator / ".hermes/profiles/work", operator / "managed/config.yaml"
    others, own = ["team/another", "team/signin"], "own-entry"
    for folder in others:
        _install_separate(home, folder, provider)
    _install_separate(home, own, own)
    enabled, listed = [*others, own], ["disk-cleanup", *spellings, own]
    with StubPlane() as plane:
        env = {"HERMES_DASHBOARD_OAUTH_CLIENT_ID": "", **_SIGN_IN_ENV[provider]}
        values = plane.profile("work")["values"]
        if source.startswith("remote"):
            env |= remote_env(plane)
            plane.upper_locks = [{"path": "plugins.disabled", "level": "tenant"}] if source == "remote locked" else []

        def save(disabled: list[str], *, first: bool = False) -> None:
            _write_lists(home, enabled, disabled if source == "local" else [])
            values["plugins"] = {"enabled": enabled}
            if source == "administrator":
                managed.parent.mkdir(exist_ok=True)
                managed.write_text(yaml.safe_dump({"plugins": {"disabled": disabled}}), encoding="utf-8")
            elif source == "remote locked" or (source == "remote inherited" and first):
                plane.upper = {"plugins": {"disabled": disabled}}
            else:
                values["plugins"]["disabled"] = disabled

        save(listed, first=True)
        refused = _gate(operator, home, **env)

        assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
        assert "SEPARATE LOADED" not in refused.stdout
        where = {"local": str(home / "config.yaml"), "administrator": f"{managed} (managed by your administrator)",
                 "remote locked": "the tenant level of Remote Config, which locks it"}.get(
                     source, "Remote Config (profile 'work' level)")
        ((old, new),) = re.findall(
            rf"For the owner of plugins\.disabled at {re.escape(where)}: replace (.+) with (.+), keep every other "
            r"current entry, and save once\. Then restart this gateway or dashboard\.\n", refused.stderr)
        old, new = (re.findall(r"'([^']+)'", names) for names in (old, new))
        assert (old, new) == (sorted(spellings), others)
        assert not re.search(r"plugins enable|remove|Add |own-entry|disk-cleanup", _refusal(refused))

        save([*(entry for entry in listed if entry not in old), *new])
        passed = _gate(operator, home, **env)
        assert "GATE PASSED" in passed.stdout, passed.stderr
        assert "SEPARATE LOADED" not in passed.stdout


@_POSIX
def test_a_shared_entry_whose_replacement_cannot_be_printed_exactly_is_left_to_the_owner(operator):
    home = operator / ".hermes/profiles/work"
    _install_separate(home, "team/sign\\in", "nous")
    _write_lists(home, ["team/sign\\in"], ["nous"])

    refused = _relaunch(operator, home, "nous")

    assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
    assert f"Ask the owner of plugins.disabled at {home / 'config.yaml'} " in refused.stderr
    assert not re.search(r"plugins enable|remove|replace|sign.*in'", _refusal(refused))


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
    command = f"`HERMES_HOME={shlex.quote(str(operator / '.hermes'))} hermes -p work plugins enable dashboard_auth/basic`"
    assert (command in refused.stderr) == configured
    assert ("The bundled password sign-in" in refused.stderr) == configured
    assert "example" not in refused.stderr


@_POSIX
def test_the_step_is_a_posix_command_on_a_posix_host():
    from hermes_cli import web_server

    assert web_server._plugin_enable_step("dashboard_auth/nous", [], []).startswith("Run `HERMES_HOME=")


@pytest.mark.platforms("windows")
def test_the_step_says_which_windows_shell_the_command_is_for():
    from hermes_cli import web_server

    assert web_server._plugin_enable_step("dashboard_auth/nous", [], []).startswith("Run in PowerShell: `& { ")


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
