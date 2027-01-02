"""The referenced-script walk reads scripts a command names by their Git Bash spelling.

Git Bash runs ``bash /c/Users/x/restart.sh``, but win32 ``Path`` reads ``/c/...`` as
drive-relative, so the walk found no file and let the wrapped gateway restart through.
"""

import pytest

from cron.lifecycle_guard import (
    GatewayLifecycleBlocked,
    check_gateway_lifecycle,
    contains_gateway_lifecycle_command_or_referenced_script as guard,
)
from hermes_constants import get_hermes_home

pytestmark = pytest.mark.platforms("windows")


def _script(path, body):
    """Write *body* to *path* and return its Git Bash spelling (``/c/...``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"#!/usr/bin/env bash\n{body}\n".encode())
    posix = path.resolve().as_posix()
    return f"/{posix[0].lower()}{posix[2:]}"


@pytest.mark.parametrize(("command", "body", "blocked"), [
    ("bash {script}", "hermes gateway restart", True),
    ("{script}", "hermes gateway restart", True),
    ("source {script}", "hermes gateway restart", True),
    ("bash {script}", "echo done", False),
])
def test_script_named_by_git_bash_path_is_scanned(tmp_path, command, body, blocked):
    script = _script(tmp_path / "target.sh", body)

    assert guard(command.format(script=script), cwd=str(tmp_path)) is blocked


def test_cron_script_calling_a_git_bash_path_is_refused(tmp_path):
    target = _script(tmp_path / "restart.sh", "hermes gateway restart")
    _script(get_hermes_home() / "scripts" / "wrapper.sh", f"bash {target}")

    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle(None, "wrapper.sh")


@pytest.mark.parametrize(("command", "body", "blocked"), [
    ("bash $HOME/target.sh", "hermes gateway restart", True),
    ('bash "${HOME}/target.sh"', "hermes gateway restart", True),
    ("source $HOME/target.sh", "hermes gateway restart", True),
    ("bash $HOME/target.sh", "echo done", False),
])
def test_script_named_under_home_variable_is_scanned(tmp_path, monkeypatch, command, body, blocked):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    _script(tmp_path / "target.sh", body)

    assert guard(command, cwd=str(tmp_path / "elsewhere")) is blocked
