"""Live voice plugins go through the profile catalog, never Auto or a vendor key."""
import asyncio
import json

import pytest

from agent.realtime_voice.registry import provider_for
from hermes_cli.plugins import get_plugin_manager

from speech.voice.live_engines import (
    LiveSessionRequest, create_live_session, normalize_voice_chat_mode, resolve_voice_live_status,
    voice_chat_modes,
)


def test_uninstalled_engine_stays_selected_but_cannot_start():
    mode = "plugin:missing"
    status = resolve_voice_live_status({"voice_chat_mode": mode})
    assert status["mode"] == status["selected"] == mode
    assert not status["available"]
    assert status["reason"]
    assert normalize_voice_chat_mode(mode) is None
    with pytest.raises(ValueError):
        create_live_session(LiveSessionRequest(engine=mode))


MODE = "plugin:local-realtime"


@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    manager = get_plugin_manager()

    def enable(port, *, mode=MODE):
        (tmp_path / "config.yaml").write_text(
            "plugins:\n  enabled: [local-realtime]\n  entries:\n    local-realtime:\n"
            f"      settings:\n        port: {port}\nvoice:\n  voice_chat_mode: '{mode}'\n  greeting: false\n",
            encoding="utf-8",
        )
        manager.discover_and_load()
        assert provider_for(MODE) is not None

    yield enable
    manager.unload()


@pytest.mark.parametrize("plugin_id, name", [("studio", "other"), ("bad/id", "bad/id"), ("plugin:a", "plugin:a")])
def test_registration_rejects_spoofed_and_invalid_plugin_ids(plugin_id, name):
    from types import SimpleNamespace

    from hermes_cli.plugins import PluginContext, PluginManifest

    ctx = PluginContext(PluginManifest(name=plugin_id, source="user"), get_plugin_manager())
    with pytest.raises(ValueError, match="plugin ID"):
        ctx.register_realtime_voice_provider(SimpleNamespace(name=name))


def test_registration_is_scoped_and_unwinds(install, tmp_path):
    from hermes_cli.web_server_profiles import _hermes_home_scope

    install(8765)
    assert normalize_voice_chat_mode(MODE) == MODE
    assert MODE in voice_chat_modes()
    assert resolve_voice_live_status()["available"]
    assert resolve_voice_live_status({"voice_chat_mode": "auto"})["mode"] != MODE
    with _hermes_home_scope(tmp_path / "other"):
        assert MODE not in voice_chat_modes()
    get_plugin_manager().unload("local-realtime")
    assert provider_for(MODE) is None
    assert not resolve_voice_live_status()["available"]


@pytest.mark.parametrize("port", [0, 65536, "'80@evil.example'"])
def test_invalid_local_port_is_unavailable(install, port):
    install(port)
    assert not resolve_voice_live_status()["available"]
    with pytest.raises(ValueError):
        create_live_session(LiveSessionRequest(engine=MODE))


def test_availability_errors_are_private_and_do_not_hide_other_engines(install, monkeypatch):
    install(8765)

    def broken():
        raise RuntimeError("private config")

    monkeypatch.setattr(provider_for(MODE), "is_available", broken)
    status = resolve_voice_live_status()
    assert not status["available"] and "private config" not in str(status)
    assert "gpt-live" in status["engines"]


def test_registered_but_unselected_provider_cannot_be_opened(install):
    install(8765, mode="chained")
    with pytest.raises(ValueError):
        create_live_session(LiveSessionRequest(engine=MODE))


@pytest.mark.asyncio
async def test_bundled_provider_duplex_and_cleanup(install):
    """A real loopback server. The client cannot pick a URL, supply a session or override tools."""
    from websockets.asyncio.server import serve

    from speech.voice.plugin_stream import run_call

    observed = []
    closed = asyncio.Event()

    async def local_server(ws):
        observed.append(ws.request.path)
        observed.append(json.loads(await ws.recv()))
        await ws.send('{"type":"session.created"}')
        await ws.send('{"type":"session.updated","session":{"secret":"private"}}')
        observed.append(json.loads(await ws.recv()))
        # A collision with the server's voice turn is recoverable. Its audio must still arrive.
        await ws.send('{"type":"error","error":{"type":"conversation_already_has_active_response"}}')
        await ws.send('{"type":"response.output_audio.delta","delta":"AAA="}')
        await ws.wait_closed()
        closed.set()

    incoming, outgoing = asyncio.Queue(), asyncio.Queue()
    async with serve(local_server, "127.0.0.1", 0) as server, asyncio.timeout(10):
        install(server.sockets[0].getsockname()[1])
        grant = create_live_session(LiveSessionRequest(engine=MODE))
        assert grant == {"engine": MODE, "transport": "realtime-v1", "greeting": ""}
        await incoming.put(json.dumps({"engine": MODE, "url": "ws://invalid", "tools": []}))
        call = asyncio.create_task(run_call(incoming.get, outgoing.put))
        assert json.loads(await outgoing.get()) == {"type": "session.updated"}
        microphone = {"type": "input_audio_buffer.append", "audio": "AQI="}
        await incoming.put(json.dumps(microphone))
        assert json.loads(await outgoing.get()) == {"type": "response.output_audio.delta", "delta": "AAA="}
        await incoming.put('{"type":"session.update"}')
        with pytest.raises(ValueError, match="Unsupported client event"):
            await call
        await closed.wait()
    path, update, frame = observed
    assert path == "/v1/realtime" and frame == microphone
    assert update["type"] == "session.update"
    assert update["session"]["audio"]["input"]["format"]["rate"] == 24000
    assert {tool["name"] for tool in update["session"]["tools"]} == {
        "ask_hermes", "steer_hermes", "cancel_hermes",
    }


@pytest.mark.asyncio
async def test_hangup_during_setup_releases_the_provider(install, monkeypatch):
    """The user hung up while the server was silent. Do not hold a call until the setup timeout."""
    from contextlib import asynccontextmanager

    from speech.voice.plugin_stream import run_call

    install(8765)
    opened, closed = asyncio.Event(), asyncio.Event()
    incoming, outgoing = asyncio.Queue(), asyncio.Queue()

    class Silent:
        async def send(self, update):
            opened.set()

        async def recv(self):
            await asyncio.Event().wait()

    @asynccontextmanager
    async def open_session():
        owner = asyncio.current_task()
        try:
            yield Silent()
        finally:
            assert asyncio.current_task() is owner
            closed.set()

    async def read():
        frame = await incoming.get()
        if frame is None:
            raise ConnectionResetError
        return frame

    monkeypatch.setattr(provider_for(MODE), "open_session", open_session)
    await incoming.put(json.dumps({"engine": MODE}))
    call = asyncio.create_task(run_call(read, outgoing.put))
    await asyncio.wait_for(opened.wait(), 3)
    await incoming.put(None)
    with pytest.raises(ConnectionResetError):
        await asyncio.wait_for(call, 1)
    assert closed.is_set() and outgoing.empty()
