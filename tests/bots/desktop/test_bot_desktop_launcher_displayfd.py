"""Sandbox SSH desktops allocate an X11 display via Xvnc -displayfd (Conner-tested path)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[3] / "bots" / "desktop" / "launcher.sh"
pytestmark = pytest.mark.platforms("linux")


def test_launcher_uses_displayfd_and_reads_the_allocated_number(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    argv_log = tmp_path / "xvnc-argv"
    env_file = tmp_path / "env"
    (bindir / "Xvnc").write_text(
        f'#!/usr/bin/env bash\n'
        f'printf "%s\\n" "$@" > "{argv_log}.tmp" && mv -f "{argv_log}.tmp" "{argv_log}"\n'
        f'fd=""; prev=""\n'
        f'for a in "$@"; do\n'
        f'  if [[ "$prev" == "-displayfd" ]]; then fd="$a"; break; fi\n'
        f'  prev="$a"\n'
        f'done\n'
        f'if [[ -n "$fd" ]]; then printf "87" >&"$fd"; fi\n'
        f'exec sleep 3\n',
        encoding="utf-8",
    )
    (bindir / "xdpyinfo").write_text(
        f'#!/bin/sh\n[ "$DISPLAY" = ":87" ] && [ -e "{argv_log}" ]\n',
        encoding="utf-8",
    )
    for stub in ("setxkbmap", "xsetroot", "xset", "dbus-run-session", "xauth"):
        (bindir / stub).write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    for exe in bindir.iterdir():
        exe.chmod(0o755)
    for tool in (
        "mkdir", "sed", "cat", "printf", "dirname", "bash", "sh", "rm", "ln", "mv", "touch", "chmod",
        "xauth", "od", "tr", "awk", "grep", "seq", "sleep", "kill", "read",
    ):
        real = shutil.which(tool)
        if real and not (bindir / tool).exists():
            (bindir / tool).symlink_to(real)
    env = {
        "PATH": str(bindir), "HOME": str(tmp_path),
        "HERMES_BD_PROFILE": "ssh-profile", "HERMES_BD_DISPLAY_NUM": "auto",
        "HERMES_BD_SOCKET": str(tmp_path / "rfb.sock"), "HERMES_BD_XAUTH": str(tmp_path / "Xauthority"),
        "HERMES_BD_ENV_FILE": str(env_file), "HERMES_BD_CONFIG_HOME": str(tmp_path / "xdg"),
    }
    subprocess.run(["bash", str(LAUNCHER)], env=env, check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    argv = argv_log.read_text(encoding="utf-8-sig").split("\n")
    assert "-displayfd" in argv and "3" in argv, argv
    assert not env_file.with_suffix(env_file.suffix + ".display").exists()
    assert not os.path.exists(tmp_path / "rfb.sock")
