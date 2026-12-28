"""A frame is bound to one loaded browser page, or to none when the page changed while the frame was taken."""
import json
import os
import subprocess
from unittest.mock import MagicMock

import pytest

from tools.computer_use import atspi_page
from tools.computer_use.atspi_page import UNSETTLED, PageReader
from tools.computer_use.cua_backend import CuaDriverBackend

ONE, TWO = ((":1.9", "/1", ("/2",)),), ((":1.9", "/1", ("/3",)),)


@pytest.mark.parametrize("reads, frames, page", [
    ([ONE, ONE], 1, ONE), ([None, ONE, ONE, ONE], 2, ONE), ([ONE, TWO, TWO, ONE], 2, UNSETTLED),
], ids=["steady", "known after the first frame", "never settles"])
def test_the_frame_is_taken_between_two_equal_reads(monkeypatch, reads, frames, page):
    backend, calls, left = CuaDriverBackend(), [], list(reads)
    backend._session = MagicMock()

    def call_tool(name, args, timeout=30.0):
        calls.append(name)
        return {"data": "", "images": [], "isError": False, "structuredContent": {
            "elements": [{"element_index": 1, "role": "AXButton", "label": "x"}]}}

    backend._session.call_tool = call_tool
    monkeypatch.setattr(backend, "page_shown", lambda target: left.pop(0))
    monkeypatch.setattr(backend, "still_shows", lambda target, page: left.pop(0) == page)
    backend.capture(mode="ax", pid=100, window_id=11)
    assert (backend.capture_page, calls.count("get_window_state")) == (page, frames)


@pytest.mark.parametrize("presses, frames, page", [("1222", 2, ONE), ("1234", 2, UNSETTLED), ("11", 1, ONE)],
                         ids=["once", "all the time", "never"])
def test_someone_who_left_the_page_and_came_back_during_the_frame_is_noticed(monkeypatch, presses, frames, page):
    """Both reads then find the same page while the frame may show the other one."""
    backend, taken, left = CuaDriverBackend(), [], list(presses)
    reader = MagicMock(read=lambda *_: ONE, shows=lambda seen: seen == ONE)
    monkeypatch.setattr(backend, "_page_reader", lambda target: (reader, {}))
    monkeypatch.setattr(backend, "last_pressed", lambda target: left.pop(0))
    monkeypatch.setattr(backend, "_capture_window_state", lambda: taken.append(1) or (None, None, [], "Twin"))
    backend.capture(mode="ax", pid=100, window_id=11)
    assert (backend.capture_page, len(taken), left) == (page, frames, [])


@pytest.fixture
def bus(monkeypatch):
    """Two browser windows of process 7 behind a scripted ``busctl``."""
    world = {"/1": {"doc": "/20", "box": [0, 0, 9, 9], "active": 0}, "/2": {"doc": "/30", "box": [5, 5, 9, 9], "active": 1}}

    def run(cmd, **_):
        if "ToolkitName" in cmd:
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"data": [{"type": "s", "data": "Chromium"}]}))
        *_, path, _interface, method = [c for c in cmd if c not in ("u", "s", "0", ":1.9")]
        if method != "GetAddress" and world.get("down"):
            raise subprocess.TimeoutExpired(cmd, 2)
        window = world.get(path)
        data = {"GetAddress": ["unix:path=x"], "GetConnectionUnixProcessID": [7],
                "GetChildren": [[[":1.9", p] for p in world if p[0] == "/"]],
                "GetRelationSet": window and [[[13, [[":1.9", window["doc"]]]]] if window["doc"] else []],
                "GetExtents": window and [window["box"]], "GetState": window and [[window["active"] << 1, 0]]}[method]
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"data": data}))

    monkeypatch.setattr(atspi_page, "locate_command", lambda name, ctx: MagicMock(command=(name,)))
    monkeypatch.setattr(atspi_page.subprocess, "run", run)
    return world


def test_only_the_target_window_counts_unless_windows_cannot_be_told_apart(bus):
    reader = PageReader(7, {})
    page = reader.read(lambda: [0, 0, 9, 9], lambda: False)
    bus["/2"]["doc"] = "/31"
    assert page == ((":1.9", "/1", ("/20",)),) and reader.shows(page)
    bus["/2"]["box"] = bus["/1"]["box"]
    assert reader.read(lambda: [0, 0, 9, 9], lambda: True)[0][1] == "/2"
    either = reader.read(lambda: [0, 0, 9, 9], lambda: False)
    bus["/2"]["doc"] = "/32"
    assert len(either) == 2 and not reader.shows(either)


def test_an_unreadable_page_is_unknown_at_capture_and_different_at_dispatch(bus):
    reader = PageReader(7, {})
    page = reader.read(lambda: [0, 0, 9, 9], lambda: False)
    bus["down"] = True
    assert not reader.shows(page) and reader.read(list, lambda: False) is None


def test_busctl_is_the_one_on_the_path_of_the_drivers_screen(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(atspi_page.subprocess, "run", lambda cmd, **_: ran.append(cmd[0]) or MagicMock(stdout="{}"))
    assert PageReader(7, {"PATH": str(tmp_path)}).read(list, bool) is None and not ran
    tool = tmp_path / "busctl"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    assert PageReader(7, {"PATH": str(tmp_path)}).read(list, bool) is None and ran == [str(tool)]


def test_the_reader_reaches_the_session_bus_of_the_drivers_screen(monkeypatch):
    """The X11 probes run with a cut-down environment; without the session bus every page would read as unknown."""
    from tools.computer_use import cua_backend

    backend = CuaDriverBackend()
    monkeypatch.setattr(backend, "_local_x11", lambda: {"DISPLAY": ":7"})
    monkeypatch.setattr(cua_backend, "cua_driver_child_env", lambda: {"DBUS_SESSION_BUS_ADDRESS": "unix:path=b", "OTHER": "x"})
    seen = []
    monkeypatch.setattr(PageReader, "read", lambda self, *_: seen.append(self.env))
    backend.page_shown({"pid": 7, "window_id": 1})
    assert seen == [{"DISPLAY": ":7", "DBUS_SESSION_BUS_ADDRESS": "unix:path=b"}]


@pytest.mark.platforms("posix")
def test_a_change_after_the_subscription_wakes_the_wait_and_a_dead_feed_only_passes_time(tmp_path):
    """A real child process stands in for ``busctl monitor``: it reports a change per line it is told to."""
    say = tmp_path / "say"
    os.mkfifo(say)
    feed = tmp_path / "busctl"
    feed.write_text(f"#!/bin/sh\necho \"$@\" > {tmp_path}/args\necho Monitoring bus message stream. >&2\nexec cat {say}\n")
    feed.chmod(0o755)
    reader = PageReader(7, {"PATH": f"{tmp_path}:/usr/bin:/bin"})
    reader._busctl, reader._app = [str(feed)], ":1.9"
    with reader.changes() as changed:
        with open(say, "w") as app:
            assert not changed(0.05)
            app.write("Member=PropertyChange\n")
            app.flush()
            assert changed(30)
            assert not changed(0.05)  # one change, one wake
        assert not changed(0.05) and not changed(0.05)
    assert "sender=':1.9'" in (tmp_path / "args").read_text()

    feed.write_text("#!/bin/sh\necho Access denied >&2\n")
    with reader.changes() as changed:
        assert changed is None
