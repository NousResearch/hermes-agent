"""The Desktop launcher must detach using commands available on PATH."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest

from tests.scripts.desktop_update.test_desktop_update_posix_handoff_protocol import _env
from tests.scripts.desktop_update.test_desktop_update_posix_marker import POSIX, _calls, _install
from tests.waiting import wait_until


@pytest.mark.platforms("linux")
def test_daemon_handoff_completes_without_usr_bin_tools(tmp_path: Path) -> None:
    home, install = _install(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "commands.txt"
    for command in ("nohup", "python3"):
        executable = shutil.which(command)
        assert executable is not None
        wrapper = bin_dir / command
        wrapper.write_text(
            f"#!/bin/sh\nprintf '%s\\n' {command} >> {shlex.quote(str(capture))}\n"
            f'exec {shlex.quote(executable)} "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
    env = _env(tmp_path, home)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    result = subprocess.run(
        ["bash", str(POSIX), "--no-ui", "--install-root", str(install)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = home / ".hermes-update-result.json"
    wait_until(receipt.exists, timeout=30, what="detached updater result")
    assert json.loads(receipt.read_text(encoding="utf-8"))["ok"] is True
    assert any(call.startswith("update --yes") for call in _calls(tmp_path))
    assert {"nohup", "python3"} <= set(capture.read_text(encoding="utf-8").splitlines())
