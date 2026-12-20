"""Host RFB socket path shared by Xvnc and the WebSocket display bridge."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from bots.desktop import runtime
from hermes_cli.web_routers import display


@pytest.mark.platforms("linux")
def test_short_private_socket_is_stable_across_profiles_and_environments(tmp_path, monkeypatch):
    # The original <HERMES_HOME>/bot-desktop/rfb.sock exceeds Xvnc's sockaddr_un limit.
    long_home = tmp_path / ("nested-" + "a" * 80) / "profiles"
    director = long_home / "director"
    engineer = long_home / "engineering"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / ("very-long-" + "b" * 100)))
    first = runtime.rfb_path_for(director)
    other = runtime.rfb_path_for(engineer)
    assert first == runtime.rfb_path_for(director)
    assert first != other
    assert len(os.fsencode(first)) < 108
    assert first.parent.stat().st_mode & 0o777 == 0o700
    assert first.parent.parent.stat().st_mode & 0o777 == 0o700
    assert first.parent.stat().st_uid == os.getuid()
    assert not first.exists()  # resolving the path alone never starts Xvnc


@pytest.mark.platforms("linux")
def test_bridge_dials_the_same_private_socket_as_launcher(tmp_path, monkeypatch):
    home = tmp_path / "profiles" / "director"
    sock = runtime.rfb_path_for(home)
    monkeypatch.setattr(display, "_dial_sandbox", lambda _home: None)

    async def exercise():
        server = await asyncio.start_unix_server(lambda _reader, writer: writer.close(), path=sock)
        try:
            reader, writer, relay = await display._open_rfb(home)
            assert relay is None
            assert await reader.read() == b""
            writer.close()
            await writer.wait_closed()
        finally:
            server.close()
            await server.wait_closed()
            sock.unlink(missing_ok=True)

    asyncio.run(exercise())


@pytest.mark.platforms("linux")
def test_bridge_keeps_a_pre_update_socket_reachable(tmp_path, monkeypatch):
    home = tmp_path / "profiles" / "director"
    legacy = home / "bot-desktop" / "rfb.sock"
    legacy.parent.mkdir(parents=True)
    legacy.touch()  # a historical socket path need only exist to test routing
    monkeypatch.setattr(display, "_dial_sandbox", lambda _home: None)
    observed = []

    async def dial(path):
        observed.append(path)
        return object(), object()

    monkeypatch.setattr(display.asyncio, "open_unix_connection", dial)
    assert runtime.reachable_rfb_path_for(home) == legacy
    reader, writer, relay = asyncio.run(display._open_rfb(home))
    assert relay is None and reader is not None and writer is not None
    assert observed == [str(legacy)]
