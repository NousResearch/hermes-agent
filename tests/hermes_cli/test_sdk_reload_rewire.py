"""A forced discovery activates an unchanged SDK plugin again without a new module; live adapters must follow."""

import asyncio
import logging
import re
import sys
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import unused_port

from gateway.config import Platform, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.run_plugin_rewire import GatewayPluginRewireMixin
from hermes_cli import plugins
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.hermes_cli.plugin_host_support import _home_with_plugins

SOURCE = """
from hermes_sdk import Plugin
plugin = Plugin()
@plugin.button("vote")
def vote(services, press): return f"voted {press.payload}"
"""


class _App:
    def __init__(self):
        self.handlers = {}
        self.error_handlers = {}

    def add_error_handler(self, callback):
        self.error_handlers[callback] = True

    def add_handler(self, handler, group=0):
        self.handlers.setdefault(group, []).append(handler)

    def remove_handler(self, handler, group=0):
        self.handlers[group].remove(handler)


def _tap(app) -> str:
    """Press the one wired button; the text Telegram shows for the tap."""
    [(callback, pattern)] = app.handlers[0]
    assert re.match(pattern, "vote:yes")
    answers = []

    async def answer(text=None):
        answers.append(text)

    message = SimpleNamespace(chat_id=1, message_id=2, message_thread_id=None, chat=SimpleNamespace(type="private"))
    user = SimpleNamespace(id=3, first_name="Ada")
    query = SimpleNamespace(data="vote:yes", from_user=user, message=message, answer=answer)
    asyncio.run(callback(SimpleNamespace(callback_query=query), None))
    return answers[0]


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_forced_discovery_replaces_the_live_button_of_an_unchanged_plugin(tmp_path, monkeypatch, mode):
    _home_with_plugins(tmp_path, monkeypatch, {"voter": SOURCE}, isolation=mode)
    monkeypatch.setattr(TelegramAdapter, "button_handler", lambda self, callback, pattern: (callback, pattern))
    monkeypatch.setattr(TelegramAdapter, "_is_callback_user_authorized", lambda self, *args, **kwargs: True)
    manager = plugins.get_plugin_manager()
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    app = _App()

    class Runner(GatewayPluginRewireMixin):
        adapters = {Platform.TELEGRAM: adapter}

    async def reload():
        Runner()._subscribe_plugin_rewire(manager)
        await asyncio.to_thread(manager.discover_and_load, True)
        await asyncio.sleep(0)

    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        module = manager._plugins["voter"].module
        assert (module is None) == (mode == "host")
        adapter._wire_plugin_handlers(app)
        assert _tap(app) == "voted yes"
        [first] = app.handlers[0]

        reloaded = []
        manager.on_plugins_reloaded(reloaded.append)
        manager.discover_and_load()  # already discovered: nothing is activated
        assert reloaded == []
        asyncio.run(reload())

        assert reloaded == [["voter"]]
        assert manager._plugins["voter"].module is module
        [fresh] = app.handlers[0]
        assert fresh is not first
        assert _tap(app) == "voted yes"
        adapter.rewire_plugin_handlers()  # same activation: the wired handler stays
        assert app.handlers[0] == [fresh] and app.handlers[0][0] is fresh
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


_INSTALLED = """
from aiohttp import web

sent = []


def telegram(app, adapter):
    async def on_error(update, context):
        pass

    app.add_error_handler(on_error)
    send = adapter.send

    async def counted(*args, **kwargs):
        sent.append(args)
        return await send(*args, **kwargs)

    adapter.send = counted


def api(app, adapter):
    async def hello(request):
        return web.Response(text="hello")

    app.router.add_get("/plugins/pipkit/hello", hello)


def register(ctx):
    ctx.register_telegram_handler(telegram)
    ctx.register_platform_handler("api_server", api)
"""


@pytest.mark.parametrize("client", ["stand_in", "ptb"])
@pytest.mark.parametrize("target", ["{module}", "{module}:register"])
def test_forced_discovery_leaves_an_installed_packages_native_handlers_alone(
        tmp_path, monkeypatch, caplog, target, client):
    """Its module outlives the reload, so what its factories did to the live clients is still current."""
    app = _App() if client == "stand_in" else pytest.importorskip("telegram.ext").Application.builder().token("1:t").build()
    module = "pipkit_function" if ":" in target else "pipkit_module"
    site = tmp_path / "site"
    info = site / f"{module}-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {module}\nVersion: 1.0\n", encoding="utf-8")
    (info / "entry_points.txt").write_text(
        f"[hermes_agent.plugins]\npipkit = {target.format(module=module)}\n", encoding="utf-8")
    (site / f"{module}.py").write_text(_INSTALLED, encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    home = _home_with_plugins(tmp_path, monkeypatch, {}, isolation="in_process")
    (home / "config.yaml").write_text("plugins:\n  enabled: [pipkit]\n  isolation: in_process\n", encoding="utf-8")
    manager = plugins.get_plugin_manager()
    telegram = TelegramAdapter(PlatformConfig(enabled=True, token="1:t", extra={}))
    key, port = "k" * 40, unused_port()
    api = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": key, "host": "127.0.0.1", "port": port}))
    delivered = []

    async def send(*args, **_kwargs):
        delivered.append(args)

    monkeypatch.setattr(telegram, "send", send)

    async def exercise() -> None:
        assert await api.connect()
        try:
            telegram._wire_plugin_handlers(app)
            for _ in range(3):
                record = manager._plugins["pipkit"]
                plugins.discover_plugins(force=True)
                assert manager._plugins["pipkit"] is not record
                telegram.rewire_plugin_handlers()
                api.rewire_plugin_handlers()
            assert len(app.error_handlers) == 1
            await telegram.send("chat", "hi")
            assert sys.modules[module].sent == delivered == [("chat", "hi")]
            async with ClientSession() as client:
                async with client.get(f"http://127.0.0.1:{port}/plugins/pipkit/hello") as reply:
                    assert (reply.status, await reply.text()) == (200, "hello")
        finally:
            await api.disconnect()

    try:
        plugins.discover_plugins(force=True)
        assert manager._plugins["pipkit"].enabled
        with caplog.at_level(logging.ERROR, logger="gateway.run_plugin_rewire"):
            asyncio.run(exercise())
        assert [r.getMessage() for r in caplog.records if r.name == "gateway.run_plugin_rewire"] == []
    finally:
        manager.unload()
        sys.modules.pop(module, None)
