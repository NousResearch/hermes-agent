"""Bot Desktop launcher: every app on the screen can publish its accessibility tree.

computer_use reads app elements over AT-SPI. The launcher used to export GTK's accessibility off switches
(``NO_AT_BRIDGE=1 GTK_A11Y=none``) for the whole session, so every capture listed bare windows (#147973).
It now starts the AT-SPI bus and switches it on (``org.a11y.Status.IsEnabled``) before the first Xfce
component, because apps such as Chromium read that switch once, at startup (#137284).

These tests run the real ``launcher.sh`` with the X server, the session bus and the Xfce components
replaced by stubs that record what they were started with.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[3] / "bots" / "desktop" / "launcher.sh"
pytestmark = pytest.mark.platforms("linux")

# Each stub appends one line to $STUB_LOG, so the log is also the order things started in.
_STUBS = {
    # The X server: stays up until the launcher kills it on exit.
    "Xvnc": 'exec sleep 30',
    # No real X server, so the readiness probes and settings tweaks just succeed.
    "xdpyinfo": "exit 0", "xprop": "exit 0", "setxkbmap": "exit 0", "xsetroot": "exit 0", "xset": "exit 0",
    "xauth": "exit 0",
    # The session bus: runs the launcher's session script (`dbus-run-session -- bash -c '...'`) in place.
    "dbus-run-session": 'shift; DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent; export DBUS_SESSION_BUS_ADDRESS; exec "$@"',
    # $STUB_BUS=1: a host with at-spi2-core, whose session bus answers for org.a11y.Bus.
    "dbus-send": 'echo "dbus-send $*" >> "$STUB_LOG"; [ "$STUB_BUS" = 1 ]',
    "xfsettingsd": 'echo "xfsettingsd NO_AT_BRIDGE=${NO_AT_BRIDGE-} GTK_A11Y=${GTK_A11Y-}" >> "$STUB_LOG"',
    "xfwm4": "exit 0",
    "xfdesktop": "exit 0",
    # The panel is the session's last component, and every app the dock starts inherits its environment.
    "xfce4-panel": 'echo "xfce4-panel NO_AT_BRIDGE=${NO_AT_BRIDGE-} GTK_A11Y=${GTK_A11Y-}" >> "$STUB_LOG"',
}


def _run_launcher(tmp_path: Path, *, bus: bool, inherited: dict[str, str] | None = None) -> list[str]:
    """Run launcher.sh end to end on stubs; returns the stub log, one line per recorded start."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in _STUBS.items():
        stub = bindir / name
        stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        stub.chmod(0o755)
    log = tmp_path / "stub.log"
    log.touch()
    env = {
        # Stubs first; the launcher's own shell tools (sed, mkdir, od...) come from the host.
        "PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path),
        "HERMES_BD_PROFILE": "t", "HERMES_BD_DISPLAY_NUM": "99",
        "HERMES_BD_SOCKET": str(tmp_path / "rfb.sock"), "HERMES_BD_XAUTH": str(tmp_path / "Xauthority"),
        "HERMES_BD_ENV_FILE": str(tmp_path / "env"), "HERMES_BD_CONFIG_HOME": str(tmp_path / "xdg"),
        "STUB_LOG": str(log), "STUB_BUS": "1" if bus else "0",
        **(inherited or {}),
    }
    subprocess.run(["bash", str(LAUNCHER)], env=env, check=True, stdin=subprocess.DEVNULL,
                   capture_output=True, timeout=60)
    return log.read_text(encoding="utf-8").splitlines()


def test_the_bus_is_started_and_switched_on_before_any_app_and_apps_keep_their_bridge(tmp_path):
    """With at-spi2-core installed, the bus is up and enabled before the first Xfce component starts, and no
    app inherits an off switch, not even one the gateway's own environment carried."""
    lines = _run_launcher(tmp_path, bus=True, inherited={"NO_AT_BRIDGE": "1", "GTK_A11Y": "none"})

    first_app = next(i for i, line in enumerate(lines) if line.startswith("xfsettingsd"))
    before = lines[:first_app]
    assert any("org.a11y.Bus.GetAddress" in line for line in before), "the bus must exist before apps start"
    assert any("IsEnabled" in line and "boolean:true" in line for line in before), (
        "apps read IsEnabled once, at startup: it must be on before the first one starts")
    for app in ("xfsettingsd", "xfce4-panel"):
        assert f"{app} NO_AT_BRIDGE= GTK_A11Y=" in lines, f"{app} would publish no accessibility tree"


def test_a_host_without_the_bus_keeps_the_bridge_off_and_still_starts_the_desktop(tmp_path):
    """Without at-spi2-core the screen is unchanged from before: the desktop still comes up, and the GTK
    bridge stays off, so apps do not each log that the accessibility bus is missing."""
    lines = _run_launcher(tmp_path, bus=False)

    assert not any("IsEnabled" in line for line in lines), "nothing to switch on without a bus"
    assert "xfce4-panel NO_AT_BRIDGE=1 GTK_A11Y=none" in lines
