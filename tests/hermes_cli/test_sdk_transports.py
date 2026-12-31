"""SDK buttons, API routes, inbound media and platform capabilities through the gateway's own checks.

Telegram's client library is answered at its boundary (its handler class and update objects); the
Telegram and API server adapters, their authorization checks and the aiohttp server are real.
"""

import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import ClientResponse, web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import Platform, PlatformConfig
from gateway.platform_registry import platform_registry
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.base import AudioFormat
from gateway.platforms.event import MessageEvent
from gateway.run import _own_policy_open_startup_violation
from hermes_cli import plugins
from hermes_cli.plugins_manifest import PluginManifest
from hermes_sdk import Plugin
from hermes_sdk.platform import RouteResponse, button_data
from plugins.platforms.telegram import adapter as telegram
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_KEY = "k" * 40

_RELAY = """
import json, os
from hermes_sdk import Plugin
from hermes_sdk.platform import RouteResponse

plugin, files = Plugin(), Plugin()
taps = []

@plugin.button("vote")
async def vote(services, press):
    taps.append(press.payload)
    return f"{os.getpid()}:{press.user_id}:{press.chat_id}:{press.message_id}:{press.payload}:{len(taps)}"

@files.http_route("POST", "/files/{name}")
async def upload(services, request):
    try:
        saved = services.media.save_inbound(request.body, filename=request.params["name"], mime_type=request.content_type)
    except ValueError as error:
        return RouteResponse(422, str(error))
    body = {"pid": os.getpid(), "path": saved.path, "mime": saved.mime_type, "query": request.query}
    return RouteResponse(201, json.dumps(body), "application/json")

plugin.include(files)
"""

_WALKIE = """
import asyncio, os
from hermes_sdk import Plugin
from hermes_sdk.platform import ChatInfo, Inbound, Platform, Receipt

plugin = Plugin()


class Walkie:
    def __init__(self, services):
        self.inbox, self.frames = asyncio.Queue(), []

    async def connect(self, dispatch, *, report_failure, is_reconnect):
        self.dispatch = dispatch
        self.listener = asyncio.get_running_loop().create_task(self.listen())
        return True

    async def listen(self):
        while True:
            user, kind = (await self.inbox.get()).split(",")
            await self.dispatch(Inbound("room" if kind == "group" else user, user, "hi", chat_type=kind))

    async def disconnect(self):
        self.listener.cancel()

    async def send(self, message):
        if message.chat_id == "inbox":
            self.inbox.put_nowait(message.text)
        return Receipt(True, message_id=f"{os.getpid()}|" + "|".join(self.frames))

    async def get_chat_info(self, chat_id):
        return ChatInfo("Walkie", "dm")

    async def begin_voice(self, chat_id, sample_rate, channels):
        if chat_id == "busy":
            return None
        self.frames.append(f"begin:{chat_id}:{sample_rate}:{channels}")
        return "s1"

    async def write_voice(self, stream_id, chunk):
        self.frames.append(f"{stream_id}:{bytes(chunk).hex()}")

    async def end_voice(self, stream_id, *, interrupted, error):
        self.frames.append(f"end:{stream_id}:{interrupted}:{error}")


plugin.platform(Platform(name="walkie", label="Walkie", available=lambda: True, create=Walkie,
                         access_policy=True, streaming_voice=True))
"""


@pytest.fixture(params=["in_process", "host"])
def load(tmp_path, monkeypatch, request):
    def start(name: str, source: str) -> tuple[Path, int]:
        home = _home_with_plugins(tmp_path, monkeypatch, {name: source}, isolation=request.param)
        manager = plugins.get_plugin_manager()
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        host = manager._running_plugin_host()
        assert (host is not None) == (request.param == "host")
        return home, host.info["pid"] if host else os.getpid()

    yield start
    manager = plugins.get_plugin_manager()
    manager.unload()
    if host := manager._running_plugin_host():
        host.shutdown()


class _Handler:
    def __init__(self, callback: Callable[[object, object], Awaitable[None]], pattern: str) -> None:
        self.callback = callback
        self.pattern = pattern


class _Application:
    def __init__(self) -> None:
        self.handlers: dict[int, list[_Handler]] = {}

    def add_handler(self, handler: _Handler, group: int = 0) -> None:
        self.handlers.setdefault(group, []).append(handler)


class _Query:
    def __init__(self, data: str, user: int) -> None:
        self.data, self.answers = data, []
        self.from_user = SimpleNamespace(id=user, first_name="Ann")
        self.message = SimpleNamespace(chat_id=7, message_id=9, message_thread_id=None,
                                       chat=SimpleNamespace(type="private"))

    async def answer(self, text: str | None = None) -> None:
        self.answers.append(text)


def test_buttons_and_routes_reach_the_plugin_only_after_gateway_checks(load, monkeypatch):
    for prefix, payload in (("ea", "1"), ("vote", "x" * 60)):
        with pytest.raises(ValueError):
            button_data(prefix, payload)
    with pytest.raises(ValueError):
        Plugin().http_route("GET", "/a/../b")(lambda services, request: RouteResponse())
    home, pid = load("relay", _RELAY)
    other = plugins.PluginContext(PluginManifest(name="other", key="other"), plugins.get_plugin_manager())
    with pytest.raises(ValueError, match="another plugin"):
        other.register_sdk_button("vote", lambda tap: None)
    monkeypatch.setattr(telegram, "CallbackQueryHandler", _Handler)
    bot = telegram.TelegramAdapter(PlatformConfig(enabled=True, token="1:x"))
    bot.set_authorization_check(lambda user_id, chat_type, chat_id, **_: user_id == "42")
    native = _Application()
    bot._wire_plugin_handlers(native)
    (handler,) = native.handlers[0]
    assert re.match(handler.pattern, button_data("vote", "yes")) and not re.match(handler.pattern, "ea:yes")
    api = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": _KEY}))
    app = web.Application()
    api._wire_plugin_handlers(app)

    async def tap(user: int) -> str | None:
        query = _Query(button_data("vote", "yes"), user)
        await handler.callback(SimpleNamespace(callback_query=query), None)
        (answer,) = query.answers
        return answer

    async def upload(client: TestClient, key: str, name: str = "note.txt") -> ClientResponse:
        return await client.post(f"/plugins/relay/files/{name}?x=1", data=b"hello",
                                 headers={"Content-Type": "text/plain", "Authorization": f"Bearer {key}"})

    async def exercise() -> None:
        assert await tap(42) == f"{pid}:42:7:9:yes:1"
        assert await tap(5) == "You are not allowed to use this button."
        assert await tap(42) == f"{pid}:42:7:9:yes:2"
        async with TestClient(TestServer(app)) as client:
            refused = await upload(client, "wrong")
            assert refused.status == 401
            saved = await upload(client, _KEY)
            assert saved.status == 201
            reply = json.loads(await saved.text())
            assert (reply["pid"], reply["mime"], reply["query"]) == (pid, "text/plain", {"x": "1"})
            stored = Path(reply["path"])
            assert stored.read_bytes() == b"hello" and stored.is_relative_to(home)
            assert len(list(stored.parent.iterdir())) == 1
            broken = await upload(client, _KEY, "broken.png")
            assert (broken.status, await broken.text()) == (422, "The image could not be read")
            assert plugins.get_plugin_manager().unload("relay")
            assert (await upload(client, _KEY)).status == 404
        assert await tap(42) == "This button is no longer available."

    asyncio.run(exercise())


def test_platform_gates_intake_on_its_policy_and_streams_voice(load, monkeypatch):
    _, pid = load("walkie", _WALKIE)
    entry = platform_registry.get("walkie")
    assert entry and (entry.own_policy_env, entry.allow_all_env) == (("", ""), "WALKIE_ALLOW_ALL_USERS")
    walkie = Platform("walkie")
    opened = SimpleNamespace(platforms={walkie: PlatformConfig(enabled=True, extra={"dm_policy": "open"})})
    assert _own_policy_open_startup_violation(opened) == "walkie: open policy without allow-all opt-in"
    monkeypatch.setenv("WALKIE_ALLOW_ALL_USERS", "true")
    assert _own_policy_open_startup_violation(opened) is None
    config = PlatformConfig(enabled=True, extra={"dm_policy": "allowlist", "allow_from": ["ann"]})
    adapter = platform_registry.create_adapter("walkie", config)
    assert adapter is not None and adapter.enforces_own_access_policy
    received: asyncio.Queue[MessageEvent] = asyncio.Queue()

    async def handle(event: MessageEvent) -> None:
        received.put_nowait(event)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: SimpleNamespace(_gateway_loop=loop))
        adapter.set_message_handler(handle)
        assert await adapter.connect()
        for text in ("bob,dm", "ann,group", "ann,dm"):
            await adapter.send("inbox", text)
        event = await asyncio.wait_for(received.get(), 10)
        assert (event.source.user_id, event.source.chat_type) == ("ann", "dm")
        assert received.empty()

        speech = AudioFormat(sample_rate=16000, channels=1, sample_width=2)
        assert adapter.supports_streaming_tts("c", speech)
        assert not adapter.supports_streaming_tts("c", AudioFormat(sample_width=4))
        assert await adapter.begin_streaming_tts("busy", speech) is None
        stream = await adapter.begin_streaming_tts("c", speech)
        assert stream is not None
        await adapter.write_streaming_tts(stream, b"\x01\x02")
        await adapter.finish_streaming_tts(stream)
        await adapter.abort_streaming_tts(stream, "late")
        await adapter.write_streaming_tts(stream, b"\x03")
        frames = (await adapter.send("report", "")).message_id
        assert frames == f"{pid}|begin:c:16000:1|s1:0102|end:s1:False:None"
        await adapter.disconnect()

    asyncio.run(exercise())
