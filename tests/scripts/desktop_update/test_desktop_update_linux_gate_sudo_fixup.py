"""The linux relaunch gate repairs a rebuilt ``chrome-sandbox`` the way the launcher does.

Every Desktop update rebuilds ``apps/desktop/release/linux-unpacked``, which
recreates ``chrome-sandbox`` owned by the user without its setuid bit. On a
host whose AppArmor policy blocks unprivileged user namespaces
(``kernel.apparmor_restrict_unprivileged_userns=1``, Ubuntu 23.10+) the
namespace sandbox is unusable too, so the gate answered ``manual`` after
EVERY update even where ``hermes desktop`` itself would have fixed the helper
silently through ``sudo -n`` (``_desktop_linux_sandbox_fixup``) on the next
launch: the app quit for the update and never came back.

The gate now runs that same non-interactive repair before giving up. It never
prompts (``sudo -n``), never follows a symlink, and only relaunches when the
helper verifies as root-owned and setuid afterwards.

Drives the real ``--self-test-gate`` entry point with PATH shims: ``unshare``
fails (the AppArmor-restricted host), ``sudo`` records its argv and plays the
part of root, ``stat`` reports the owner the shim ``sudo`` recorded.
"""
from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

POSIX_SH = Path(__file__).resolve().parent.parent.parent.parent / "scripts" / "desktop-update" / "posix.sh"

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="linux relaunch gate (GNU stat)")


def _exe(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _shims(tmp_path: Path, *, sudo_ok: bool) -> tuple[Path, Path]:
    """PATH dir with failing ``unshare``, a fake ``sudo`` and a ``stat`` that honours its chown."""
    shim = tmp_path / "bin"
    shim.mkdir()
    log = tmp_path / "sudo.log"
    owner = tmp_path / "owner"  # what the fake chown "set"
    _exe(shim / "unshare", "exit 1\n")
    if sudo_ok:
        _exe(shim / "sudo",
             f'printf "%s\\n" "$*" >> "{log}"\n'
             '[ "$1" = "-n" ] || exit 1\n'
             'shift\n'
             'case "$1" in\n'
             f'  chown) echo 0 > "{owner}" ;;\n'
             '  chmod) chmod "$2" "$4" || exit 1 ;;\n'  # chmod 4755 -- <path>: owner may set setuid
             '  *) exit 1 ;;\n'
             'esac\n')
    else:
        _exe(shim / "sudo", f'printf "%s\\n" "$*" >> "{log}"\necho "sudo: a password is required" >&2\nexit 1\n')
    real_stat = subprocess.run(["bash", "-c", "command -v stat"], capture_output=True, text=True,
                               check=True).stdout.strip()
    _exe(shim / "stat",
         f'if [ "$1" = "-c" ] && [ "$2" = "%u" ] && [ -f "{owner}" ]; then cat "{owner}"; exit 0; fi\n'
         f'exec "{real_stat}" "$@"\n')
    return shim, log


def _install(tmp_path: Path) -> tuple[Path, Path]:
    unpacked = tmp_path / "root" / "apps" / "desktop" / "release" / "linux-unpacked"
    unpacked.mkdir(parents=True)
    (unpacked / "Hermes").touch()
    sandbox = unpacked / "chrome-sandbox"
    sandbox.write_bytes(b"\x7fELF")
    sandbox.chmod(0o755)
    return tmp_path / "root", unpacked


def _gate(install_root: Path, unpacked: Path, shim: Path) -> str:
    env = {k: v for k, v in os.environ.items() if k != "ELECTRON_DISABLE_SANDBOX"}
    env["PATH"] = f"{shim}{os.pathsep}{env['PATH']}"
    out = subprocess.run(
        ["bash", str(POSIX_SH), "--self-test-gate", "--install-root", str(install_root),
         "--relaunch-target", str(unpacked / "Hermes")],
        capture_output=True, text=True, check=True, env=env, stdin=subprocess.DEVNULL,
    )
    return out.stdout.strip().split(":", 1)[0]


def test_rebuilt_helper_is_repaired_without_a_prompt_and_relaunches(tmp_path):
    root, unpacked = _install(tmp_path)
    shim, log = _shims(tmp_path, sudo_ok=True)
    assert _gate(root, unpacked, shim) == "relaunch"
    sandbox = str(unpacked / "chrome-sandbox")
    assert log.read_text().splitlines() == [
        f"-n chown root:root -- {sandbox}",
        f"-n chmod 4755 -- {sandbox}",
    ]
    assert (unpacked / "chrome-sandbox").stat().st_mode & stat.S_ISUID


def test_password_sudo_still_gates_manual(tmp_path):
    """No passwordless sudo: one non-interactive attempt, then the old manual outcome."""
    root, unpacked = _install(tmp_path)
    shim, log = _shims(tmp_path, sudo_ok=False)
    assert _gate(root, unpacked, shim) == "manual"
    assert log.read_text().splitlines() == [f"-n chown root:root -- {unpacked / 'chrome-sandbox'}"]


def test_symlinked_helper_is_never_chowned(tmp_path):
    """chown/chmod must not follow a link someone planted in the release dir."""
    root, unpacked = _install(tmp_path)
    target = tmp_path / "elsewhere"
    target.write_bytes(b"x")
    (unpacked / "chrome-sandbox").unlink()
    (unpacked / "chrome-sandbox").symlink_to(target)
    shim, log = _shims(tmp_path, sudo_ok=True)
    assert _gate(root, unpacked, shim) == "manual"
    assert not log.exists()


def test_user_opt_out_wins_before_any_sudo(tmp_path):
    """A sandbox opt-out still relaunches without touching sudo."""
    root, unpacked = _install(tmp_path)
    shim, log = _shims(tmp_path, sudo_ok=True)
    env = {k: v for k, v in os.environ.items()}
    env["PATH"] = f"{shim}{os.pathsep}{env['PATH']}"
    env["ELECTRON_DISABLE_SANDBOX"] = "1"
    out = subprocess.run(
        ["bash", str(POSIX_SH), "--self-test-gate", "--install-root", str(root),
         "--relaunch-target", str(unpacked / "Hermes")],
        capture_output=True, text=True, check=True, env=env, stdin=subprocess.DEVNULL,
    )
    assert out.stdout.strip().split(":", 1)[0] == "relaunch"
    assert not log.exists()
