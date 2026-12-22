"""A forced discovery activates an unchanged SDK plugin again without a new module; live adapters must follow."""

import asyncio
import re
from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig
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
