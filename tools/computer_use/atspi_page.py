"""Which page a Linux browser window shows, by the accessibility object that stands for it.

A title does not identify a page: two tabs can share one, and a page can rename itself. A Chromium window's AT-SPI frame
points at the document it shows (the EMBEDS relation). That object belongs to one load of one tab: another tab, a
followed link or a reload gives another object, while a new title or new contents do not. So an equal answer means the
same loaded page, not the same contents. Read with ``busctl`` (systemd); without it, or for an app whose window embeds
no document, there is no answer and callers decide without one.
"""

from __future__ import annotations

import json
import subprocess

from hermes_platform.resolver import LookupContext, locate_command

_ACCESSIBLE = "org.a11y.atspi.Accessible"
_COMPONENT = "org.a11y.atspi.Component"
_ROOT = "/org/a11y/atspi/accessible/root"
_EMBEDS, _ACTIVE = 13, 1  # AtspiRelationType, bit in the first AtspiState word
_FAILURES = (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError)

# One ``(bus name, frame, documents)`` per window that could be the target; usually exactly one.
Page = tuple[tuple[str, str, tuple[str, ...]], ...]
UNSETTLED: Page = (("", "", ()),)  # the page kept changing while its frame was taken: equal to no later read


class PageReader:
    """The browser windows of one process on one local X display."""

    def __init__(self, pid: int, env: dict[str, str]):
        self.pid, self.env = pid, env
        self._busctl = locate_command("busctl", LookupContext(path=env.get("PATH"))).command
        self._bus: list[str] = []
        self._app = ""
        self._pids: dict[str, int] = {}  # bus names are never reused
        self._other: set[str] = set()  # apps of another toolkit: asked once, then left alone

    def read(self, geometry, active) -> Page | None:
        """``geometry()`` and ``active()`` describe the target window and run only when several windows show a page.
        Windows they cannot tell apart are all returned: a change in any of them then counts."""
        if not self._busctl:
            return None
        try:
            if (not self._app and not self._find_app()) or self._app in self._other:
                return None
            pages = [(self._app, f, docs) for f in self._children(_ROOT) if (docs := self._documents(f))]
            if len(pages) > 1:
                bounds = geometry()
                pages = [p for p in pages if self._call(p[0], p[1], _COMPONENT, "GetExtents", "u", "0")[0] == bounds] or pages
            if len(pages) > 1 and active():
                pages = [p for p in pages if self._call(p[0], p[1], _ACCESSIBLE, "GetState")[0][0] >> _ACTIVE & 1] or pages
            return tuple(pages) or None
        except _FAILURES:
            self._app, self._bus = "", []
            return None

    def shows(self, page: Page) -> bool:
        """Whether the same windows still show the same documents. An unreadable one does not count as the same."""
        try:
            return page != UNSETTLED and all(self._documents(frame, app) == docs for app, frame, docs in page)
        except _FAILURES:
            return False

    def _call(self, *args: str, bus: list[str] | None = None) -> list:
        done = subprocess.run([*self._busctl, *(self._bus if bus is None else bus), "--json=short", "call", *args],
                              capture_output=True, text=True, encoding="utf-8", timeout=2, check=True, env=self.env,
                              stdin=subprocess.DEVNULL)
        return json.loads(done.stdout)["data"]

    def _find_app(self) -> bool:
        if not self._bus:
            address = self._call("org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus", "GetAddress", bus=["--user"])[0]
            self._bus = [f"--address={address}"]
        for name, _path in self._call("org.a11y.atspi.Registry", _ROOT, _ACCESSIBLE, "GetChildren")[0]:
            if name not in self._pids:
                self._pids[name] = self._call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
                                              "GetConnectionUnixProcessID", "s", name)[0]
            if self._pids[name] == self.pid:
                toolkit = self._call(name, _ROOT, "org.freedesktop.DBus.Properties", "Get", "ss",
                                     "org.a11y.atspi.Application", "ToolkitName")[0]["data"]
                if toolkit != "Chromium":
                    self._other.add(name)
                self._app = name
                return True
        return False

    def _children(self, path: str) -> list[str]:
        return [child for _name, child in self._call(self._app, path, _ACCESSIBLE, "GetChildren")[0]]

    def _documents(self, frame: str, app: str = "") -> tuple[str, ...]:
        relations = self._call(app or self._app, frame, _ACCESSIBLE, "GetRelationSet")[0]
        return tuple(path for kind, targets in relations if kind == _EMBEDS for _name, path in targets)
