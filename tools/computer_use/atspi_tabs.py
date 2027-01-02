"""Which tabs a Linux browser process has, by the accessibility objects that stand for them.

A tab's title is not its identity: pages retitle themselves while nobody touches the tab. cua-driver reports titles
only. The AT-SPI object behind a tab keeps its path for as long as the tab exists, moves with it and is not shared by
two tabs of the same title. ``busctl`` (systemd) reads those paths; without it, or on any other desktop, there is no
identity and callers must fall back to comparing titles.
"""

from __future__ import annotations

import json
import subprocess
import sys

from hermes_platform.resolver import LookupContext, locate_command

_ACCESSIBLE = "org.a11y.atspi.Accessible"
_ROOT = "/org/a11y/atspi/accessible/root"
_FRAME, _PAGE_TAB_LIST, _PANEL = 23, 38, 39  # AtspiRole
_MAX_DEPTH, _MAX_NODES = 7, 400  # per window

Tabs = tuple[tuple[str, ...], ...]


class TabObjects:
    """The tab strips of one browser process. ``read`` is one short call per strip once they have been found."""

    def __init__(self, pid: int, env: dict[str, str]):
        self.pid = pid
        self.env = {k: env[k] for k in ("PATH", "HOME", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in env}
        self._busctl = locate_command("busctl", LookupContext(path=self.env.get("PATH", ""))).command
        self._bus: list[str] = []
        self._app = ""
        self._windows: list[str] = []
        self._strips: list[str] = []

    def read(self) -> Tabs | None:
        """Every strip of the process, each as its children's object paths in order, and the process's own bus name.
        ``None`` when unknown.
        A window opened or closed changes the answer too: equal answers mean the same tabs in the same order."""
        if sys.platform != "linux" or not self._busctl:
            return None
        try:
            if not self._app and not self._find_app():
                return None
            windows = self._children(_ROOT)
            if windows != self._windows:
                self._windows, self._strips = [], [self._find_strip(w) for w in windows]
                self._windows = windows
            return ((self._app, *windows), *(tuple(self._children(s)) for s in self._strips)) if windows else None
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError):
            self._app, self._windows = "", []
            return None

    def _call(self, *args: str, bus: list[str] | None = None) -> list:
        done = subprocess.run([*self._busctl, *(self._bus if bus is None else bus), "--json=short", "call", *args],
                              capture_output=True, text=True, encoding="utf-8", timeout=2, check=True, env=self.env,
                              stdin=subprocess.DEVNULL)
        return json.loads(done.stdout)["data"]

    def _find_app(self) -> bool:
        address = self._call("org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus", "GetAddress", bus=["--user"])[0]
        self._bus = [f"--address={address}"]
        for name, _path in self._call("org.a11y.atspi.Registry", _ROOT, _ACCESSIBLE, "GetChildren")[0]:
            pid = self._call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
                             "GetConnectionUnixProcessID", "s", name)[0]
            if pid == self.pid:
                self._app = name
                return True
        return False

    def _children(self, path: str) -> list[str]:
        return [child for _name, child in self._call(self._app, path, _ACCESSIBLE, "GetChildren")[0]]

    def _find_strip(self, window: str) -> str:
        """The one strip of this window. None or several raise: a window left out would pass for unchanged.
        Only plain containers are entered, never page contents: those are large, and their tab widgets are not the
        browser's."""
        strips, todo, seen = [], [(window, 0)], 0
        while todo:
            path, depth = todo.pop(0)
            for child in self._children(path):
                seen += 1
                if seen > _MAX_NODES:
                    raise ValueError("browser window too large to search")
                role = self._call(self._app, child, _ACCESSIBLE, "GetRole")[0]
                if role == _PAGE_TAB_LIST:
                    strips.append(child)
                elif role in (_FRAME, _PANEL) and depth + 1 < _MAX_DEPTH:
                    todo.append((child, depth + 1))
        if len(strips) != 1:
            raise ValueError(f"{len(strips)} tab strips in one browser window")
        return strips[0]
