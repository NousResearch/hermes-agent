"""A viewer stream belongs to the screen it dialled.

A profile can be moved to another screen while a viewer is connected. The old socket still shows (and would
type into) the old screen, so control taken on the new screen must neither open the old stream's input nor be
handed back when that stream closes. The bridge also owns everything it opened, however it ends.
"""

from __future__ import annotations

import asyncio
import contextlib

import pytest

from bots.desktop import lease, runtime, screen_registry
from hermes_cli.web_routers import display
from tests.bot_desktop_lease import reset_lease
from tests.bots.desktop.test_bot_desktop_screen_provider import (
    _HANDSHAKE,
    _KEY_EVENT,
    _SET_PIXEL_FORMAT,
    _register,
    _RfbWs,
    RecordingScreen,
)
from tests.waiting import async_wait_until

_VIEWER = "viewer-1"
_WATCHED = _HANDSHAKE + _SET_PIXEL_FORMAT


class _Writer:
    """The provider's end of the stream: records what reached the screen and whether it was closed."""

    def __init__(self):
        self.sent = bytearray()
        self.closed = False

    def write(self, data):
        self.sent.extend(data)

    async def drain(self):
        pass

    def close(self):
        self.closed = True

    async def wait_closed(self):
        pass


class _Screen(RecordingScreen):
    """A provider whose screen can be switched, handing out a new in-memory stream per dial."""

    def __init__(self, home, sid):
        super().__init__(name="vm", serves=(home,), running=True, sid=sid)
        self.streams: list[_Writer] = []

    async def open_rfb(self):
        self.streams.append(_Writer())
        return asyncio.StreamReader(), self.streams[-1]


@pytest.fixture
def screen(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    screen_registry._reset_for_tests()
    reset_lease()
    provider = _Screen(str(home), "a")
    handle = _register(provider)
    yield provider, str(home)
    handle.dispose()
    reset_lease()
    screen_registry._reset_for_tests()


async def _connect(provider, home):
    ws, dials = _RfbWs(), len(provider.streams)
    task = asyncio.create_task(display._bridge(ws, {"hermes_home": home, "viewer_id": _VIEWER}))
    for data in (_HANDSHAKE, _SET_PIXEL_FORMAT):
        await ws.incoming.put({"type": "websocket.receive", "bytes": data})
    await async_wait_until(lambda: len(provider.streams) > dials and bytes(provider.streams[-1].sent) == _WATCHED)
    return ws, task, provider.streams[-1]


async def _end(task):
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def _move(provider, home, sid):
    """Another request resolves the profile's screen after the provider switched it."""
    provider.sid = sid
    lease.bind_screen("vm", f"vm:{sid}", profile_key=home)


def _move_unannounced(provider, home, sid):
    """The same move made by another gateway process: only the file changes."""
    provider.sid = sid
    lease._write_binding(home, lease.ScreenBinding("vm", f"vm:{sid}"))


@pytest.mark.parametrize("move", [_move, _move_unannounced])
def test_control_of_the_new_screen_does_not_type_into_the_old_one(screen, monkeypatch, move):
    provider, home = screen
    monkeypatch.setattr(display, "_LEASE_REFRESH_S", 0.0)

    async def run():
        ws, task, old = await _connect(provider, home)
        move(provider, home, "b")
        lease.acquire(_VIEWER, profile_key=home)
        await ws.incoming.put({"type": "websocket.receive", "bytes": _KEY_EVENT})
        await asyncio.wait_for(task, 10)  # the stale stream ends by itself
        return ws, old

    ws, old = asyncio.run(run())
    assert bytes(old.sent) == _WATCHED
    assert old.closed
    assert ws.close_code is not None


def test_a_moved_viewer_reconnects_and_drives_the_new_screen(screen, monkeypatch):
    provider, home = screen
    monkeypatch.setattr(display, "_LEASE_REFRESH_S", 0.0)

    async def run():
        _ws, task, _old = await _connect(provider, home)
        _move(provider, home, "b")
        await asyncio.wait_for(task, 10)
        ws, task, new = await _connect(provider, home)
        lease.acquire(_VIEWER, profile_key=home)
        await ws.incoming.put({"type": "websocket.receive", "bytes": _KEY_EVENT})
        await async_wait_until(lambda: bytes(new.sent) == _WATCHED + _KEY_EVENT)
        await ws.incoming.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(task, 10)

    asyncio.run(run())
    assert lease.get(home).holder == lease.AGENT, "closing the viewer of the current screen still hands back"


def test_closing_the_old_stream_keeps_control_of_the_new_screen(screen, monkeypatch):
    provider, home = screen
    # Neither poll runs: the move is still unnoticed when the viewer closes the old stream.
    monkeypatch.setattr(display, "_LEASE_REFRESH_S", 3600.0)
    monkeypatch.setattr(display, "_EVICTION_POLL_S", 3600.0)

    async def run():
        ws, task, _old = await _connect(provider, home)
        _move_unannounced(provider, home, "b")
        lease._listeners.clear()  # the takeover happens in that other process too
        lease.acquire(_VIEWER, profile_key=home)
        await ws.incoming.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(task, 10)

    asyncio.run(run())
    after = lease.get(home)
    assert (after.holder, after.viewer_id) == (lease.HUMAN, _VIEWER)


@pytest.mark.parametrize("moves", [1, 100])
def test_a_move_while_the_viewer_is_opening_never_pairs_two_screens(screen, monkeypatch, moves):
    """The profile goes to another provider after its screen was chosen, before that screen was recorded.
    The viewer opens the new screen; a profile that never settles is refused."""
    provider, home = screen
    other_provider = _Screen(home, "x")
    other_provider._name = "other"
    lease.bind_screen("vm", "vm:a", profile_key=home)  # the owner is asked first, so "vm" is the one chosen
    other = _register(other_provider)
    choose = runtime.screen_provider
    chosen_names = []

    def moved_after_choosing():
        chosen = choose()
        chosen_names.append(chosen[0].name)
        if len(chosen_names) <= moves:
            target = "other" if chosen[0].name == "vm" else "vm"
            lease.bind_screen(target, f"{target}:x", profile_key=home)
        return chosen

    monkeypatch.setattr(runtime, "screen_provider", moved_after_choosing)
    ws = _RfbWs()
    ws.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
    try:
        asyncio.run(asyncio.wait_for(display._bridge(ws, {"hermes_home": home, "viewer_id": _VIEWER}), 10))
    finally:
        other.dispose()
    assert provider.streams == []
    if moves == 1:
        assert chosen_names == ["vm", "other"]
        assert len(other_provider.streams) == 1 and other_provider.streams[0].closed
    else:
        assert other_provider.streams == []
        assert ws.close_code == 4001


def test_release_for_a_screen_the_profile_has_left_changes_nothing(screen):
    _provider, home = screen
    lease.bind_screen("vm", "vm:a", profile_key=home)
    old = lease.binding(home)
    lease.bind_screen("vm", "vm:b", profile_key=home)
    held = lease.acquire(_VIEWER, profile_key=home)

    assert lease.release(_VIEWER, profile_key=home, screen=old) == held
    assert lease.get(home) == held
    assert lease.release(_VIEWER, profile_key=home, screen=lease.binding(home)).holder == lease.AGENT


def test_cancelling_the_request_leaves_no_bridge_task_running(screen):
    provider, home = screen

    async def run():
        _ws, task, writer = await _connect(provider, home)
        await _end(task)
        left = [t for t in asyncio.all_tasks() if not t.done() and t is not asyncio.current_task()]
        return writer, [t.get_coro().__qualname__ for t in left]

    writer, left = asyncio.run(run())
    assert writer.closed
    assert left == []


def test_a_lease_file_that_is_not_text_reads_as_human_held(screen):
    _provider, home = screen
    path = lease._path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xfe\x00{")

    assert lease.get(home).holder == lease.HUMAN
    assert lease.acquire(_VIEWER, profile_key=home).viewer_id == _VIEWER, "the next takeover repairs the file"
    assert lease.release(_VIEWER, profile_key=home).holder == lease.AGENT


def test_an_error_after_dialling_still_closes_the_stream(screen, monkeypatch):
    provider, home = screen

    def broken(_listener):
        raise ValueError("no listeners today")

    monkeypatch.setattr(lease, "on_change", broken)
    ws = _RfbWs()
    with pytest.raises(ValueError, match="no listeners today"):
        asyncio.run(display._bridge(ws, {"hermes_home": home, "viewer_id": _VIEWER}))
    assert provider.streams[-1].closed
    assert ws.close_code is not None


def test_a_failed_first_lease_read_leaves_no_listener(screen, monkeypatch):
    provider, home = screen
    before = list(lease._listeners)

    def broken(*_args):
        raise ValueError("no lease today")

    monkeypatch.setattr(display, "_apply_lease_to_viewer", broken)
    with pytest.raises(ValueError, match="no lease today"):
        asyncio.run(display._bridge(_RfbWs(), {"hermes_home": home, "viewer_id": _VIEWER}))
    assert provider.streams[-1].closed
    assert list(lease._listeners) == before
