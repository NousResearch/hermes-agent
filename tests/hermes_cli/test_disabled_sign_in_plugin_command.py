"""The auth-gate refusal for a disabled sign-in plugin names the config that disables it, and the command
it prints edits that config even when ``hermes profile use`` made another profile sticky.

The gate and the printed command both run as real processes: the command is typed into ``/bin/sh`` by an
operator whose shell has no HERMES_HOME, with ``hermes`` on PATH being this checkout's CLI. Only the package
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

pytestmark = pytest.mark.platforms("linux", "macos")  # runs the printed line through /bin/sh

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
}


@pytest.fixture
def operator(tmp_path):
    """HOME with the plugin disabled in every home, and profile ``other`` sticky in both roots."""
    user = tmp_path / "user"
    for root in (".hermes", "team's hermes"):
        for home in (root, f"{root}/profiles/work", f"{root}/profiles/other"):
            (user / home).mkdir(parents=True)
        (user / root / "active_profile").write_text("other\n", encoding="utf-8")
    (user / ".hermes/team").mkdir()
    for home in _configs(user):
        (user / home / "config.yaml").write_text(yaml.safe_dump(_DISABLED), encoding="utf-8")
    shim = tmp_path / "bin" / "hermes"
    shim.parent.mkdir()
    shim.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -c {shlex.quote(_CLI)} "$@"\n', encoding="utf-8")
    shim.chmod(0o755)
    return user


def _configs(user: Path) -> list[str]:
    return [*_HOMES.values(), ".hermes/profiles/other", "team's hermes/profiles/other"]


def _run(argv, user: Path, **extra) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_")}
    env.update(HOME=str(user), PYTHONPATH=str(_REPO), HERMES_MANAGED_DIR=str(user / "managed"),
               PATH=f"{user.parent / 'bin'}{os.pathsep}{env.get('PATH', '')}", **extra)
    return subprocess.run(argv, env=env, cwd=user, capture_output=True, text=True, timeout=120, check=False)


def _gate(user: Path, home: Path) -> subprocess.CompletedProcess:
    return _run([sys.executable, "-c", _GATE], user, HERMES_HOME=str(home),
                HERMES_DASHBOARD_OAUTH_CLIENT_ID="agent:test-instance")


@pytest.mark.parametrize("launch", _HOMES)
def test_the_printed_command_re_enables_the_plugin_in_the_refused_home(operator, launch):
    home = operator / _HOMES[launch]
    refused = _gate(operator, home)

    assert "GATE PASSED" not in refused.stdout and refused.returncode != 0
    assert f"plugins.disabled in {home / 'config.yaml'}" in refused.stderr
    command = re.search(r"`([^`]*plugins enable dashboard_auth/nous)`", refused.stderr).group(1)
    done = _run(["/bin/sh", "-c", command], operator)

    assert done.returncode == 0, (command, done.stdout, done.stderr)
    enabled = [name for name in _configs(operator)
               if "dashboard_auth/nous" not in (yaml.safe_load((operator / name / "config.yaml").read_text(
                   encoding="utf-8")).get("plugins", {}).get("disabled") or [])]
    assert enabled == [_HOMES[launch]], command
    assert "GATE PASSED" in _gate(operator, home).stdout


def test_a_list_the_administrator_pins_is_not_answered_with_a_command_that_would_be_refused(operator):
    (operator / "managed").mkdir()
    (operator / "managed" / "config.yaml").write_text(yaml.safe_dump(_DISABLED), encoding="utf-8")

    refused = _gate(operator, operator / ".hermes")

    assert refused.returncode != 0
    assert "managed by your administrator" in refused.stderr
    assert "plugins enable dashboard_auth/nous" not in refused.stderr


def test_the_disabled_password_plugin_hint_is_pinned_too(operator):
    home = operator / ".hermes/profiles/work"
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"disabled": ["basic", "dashboard_auth/nous"]},
        "dashboard": {"basic_auth": {"username": "ops", "password": "example"}}}), encoding="utf-8")

    refused = _gate(operator, home)

    assert "`hermes -p work plugins enable basic`" in refused.stderr
    assert str(home / "config.yaml") in refused.stderr
