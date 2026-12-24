"""The macOS hand-off survives Apple developer tools that refuse to run.

`/usr/bin/python3`, `/usr/bin/git` and `/usr/bin/clang` are shims over the selected
developer directory, and all of them exit 69 until a new Xcode's license is accepted.
These drive the real `posix.sh` through Apple's real shims, pointed at a developer
directory whose tools refuse the way an unlicensed Xcode's do.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("macos")

SHIM_DIR = Path(__file__).resolve().parents[3] / "scripts" / "desktop-update"
COMMAND_LINE_TOOLS = Path("/Library/Developer/CommandLineTools")
LICENSE_ERROR = "You have not agreed to the Xcode license agreements."

requires_command_line_tools = pytest.mark.skipif(
    not (COMMAND_LINE_TOOLS / "usr/bin/git").exists(), reason="needs Apple's Command Line Tools"
)

FAKE_HERMES = """#!/usr/bin/env bash
case "$*" in *--help*) echo "--keep-stash"; exit 0 ;; esac
{
  echo "developer_dir=${DEVELOPER_DIR-<unset>}"
  echo "git=$(/usr/bin/git --version 2>&1)"
  echo "process_group=$(ps -o pgid= -p $$ | tr -d ' ')"
  echo "hangup=$(/usr/bin/perl -e 'print $SIG{HUP} || "DEFAULT"' 2>/dev/null)"
} > "$HERMES_HOME/update-env"
"""


def _write_exe(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def unlicensed_xcode(tmp_path) -> Path:
    developer_dir = tmp_path / "Xcode.app" / "Contents" / "Developer"
    for tool in ("xcrun", "python3", "git", "clang"):
        _write_exe(developer_dir / "usr/bin" / tool, f"#!/bin/sh\necho '{LICENSE_ERROR}' >&2\nexit 69\n")
    for shim in ("/usr/bin/python3", "/usr/bin/git"):
        refused = subprocess.run(
            [shim, "--version"], env={**os.environ, "DEVELOPER_DIR": str(developer_dir)},
            capture_output=True, text=True, check=False,
        )
        assert (refused.returncode, refused.stderr.strip()) == (69, LICENSE_ERROR)
    return developer_dir


def _update(tmp_path: Path, developer_dir: str | None) -> dict[str, str]:
    """Run the hand-off on a current install; return what its update child saw."""
    home = tmp_path / "home"
    install = home / "hermes-agent"
    (install / "pm").mkdir(parents=True)
    _write_exe(install / ".hermes/bin/hermes", FAKE_HERMES)
    env = {**os.environ, "TMPDIR": str(tmp_path), "HERMES_HOME": str(home)}
    env.pop("DEVELOPER_DIR", None)
    if developer_dir is not None:
        env["DEVELOPER_DIR"] = developer_dir

    launcher = subprocess.run(
        ["/bin/bash", str(SHIM_DIR / "posix.sh"), "--install-root", str(install), "--no-ui", "--no-gateway"],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert launcher.returncode == 0, f"the updater never started (exit {launcher.returncode})"

    result = home / ".hermes-update-result.json"
    wait_until(result.exists, timeout=45, what="the hand-off result")
    assert json.loads(result.read_text(encoding="utf-8"))["ok"] is True
    return dict(line.split("=", 1) for line in (home / "update-env").read_text(encoding="utf-8").splitlines())


def test_update_detaches_when_apples_python_refuses(tmp_path, unlicensed_xcode):
    seen = _update(tmp_path, str(unlicensed_xcode))

    assert int(seen["process_group"]) != os.getpgrp()
    assert seen["hangup"] == "DEFAULT"


def test_progress_panel_opens_when_apples_python_refuses(tmp_path, unlicensed_xcode):
    scripts = tmp_path / "desktop-update"
    shutil.copytree(SHIM_DIR, scripts)
    (scripts / "update-panel.js").write_text("delay(20)\n", encoding="utf-8")
    home = tmp_path / "home"
    install = home / "hermes-agent"
    install.mkdir(parents=True)

    proc = subprocess.run(
        ["/bin/bash", str(scripts / "posix.sh"), "--install-root", str(install), "--self-test-ui"],
        env={
            **os.environ,
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "TMPDIR": str(tmp_path),
            "HERMES_HOME": str(home),
            "DEVELOPER_DIR": str(unlicensed_xcode),
            "HERMES_SELFTEST_HOLD_SECONDS": "0",
        },
        capture_output=True, text=True, timeout=60, check=False,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "shim: status panel pid=" in proc.stdout


@requires_command_line_tools
def test_update_uses_the_command_line_tools_when_xcode_refuses(tmp_path, unlicensed_xcode):
    seen = _update(tmp_path, str(unlicensed_xcode))

    assert seen["developer_dir"] == str(COMMAND_LINE_TOOLS)
    assert seen["git"].startswith("git version ")


@requires_command_line_tools
@pytest.mark.parametrize("explicit", [False, True])
def test_update_keeps_developer_tools_that_work(tmp_path, explicit):
    selected = None
    if explicit:
        selected = subprocess.check_output(["/usr/bin/xcode-select", "-p"], text=True).strip()

    seen = _update(tmp_path, selected)

    assert seen["developer_dir"] == (selected or "<unset>")
    assert seen["git"].startswith("git version ")
