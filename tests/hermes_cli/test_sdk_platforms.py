"""Exercise text delivery through the gateway's profile-scoped platform registry."""

import asyncio
import os
from types import SimpleNamespace

import pytest

from gateway.config import PlatformConfig
from gateway.platform_registry import platform_registry
from gateway.platforms.msgraph_webhook import MSGraphWebhookAdapter
from gateway.run_plugin_rewire import (
    snapshot_platform_factories,
    wire_platform_handlers,
)
from hermes_cli import plugins
from hermes_cli.plugin_validate import validate_plugin_dir


@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    folder = tmp_path / "plugins" / "courier"
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text(
        "name: courier\nversion: 1.0.0\nkind: platform\ndescription: Local courier\n"
    )

    def load(mode, source):
        (folder / "__init__.py").write_text(source)
        (tmp_path / "config.yaml").write_text(
            f"plugins:\n  enabled: [courier]\n  isolation: {mode}\n"
        )
        if source == _PACKAGE:
            report = validate_plugin_dir(folder)
            assert report.ok and not report.warnings, report.to_dict()
        plugins.discover_plugins(force=True)
        return plugins.get_plugin_manager()

    yield load
    manager = plugins.get_plugin_manager()
    manager.unload()
    if host := manager._running_plugin_host():
        host.shutdown()


_PACKAGE = """
import os
from hermes_sdk import Plugin
from hermes_sdk.platform import ChatInfo, DirectMessage, GraphNotification, Outbound, Platform, SendResult

plugin, group = Plugin(), Plugin()
connected = False

async def connect(reconnect):
    global connected
    connected = reconnect
    return connected

async def disconnect():
    global connected
    connected = False

async def register(message: Outbound):
    assert isinstance(message, Outbound)
    if not connected:
        return SendResult(error='offline')
    return SendResult(message_id=f'{os.getpid()}:{message.chat_id}:{message.thread_id}:{message.reply_to}:{message.content}')

observed = []

@group.platform_handler('discord.dm')
async def observe(event: DirectMessage):
    assert isinstance(event, DirectMessage)
    observed.append(f'{os.getpid()}:{event.chat_id}:{event.sender_id}:{event.message_id}:{event.content}')

changes = []

@group.platform_handler('msgraph_webhook')
async def accept(event: GraphNotification):
    assert isinstance(event, GraphNotification)
    changes.append(f'{os.getpid()}:{event.notification_id}:{event.meeting_id}')

async def info(chat_id):
    if chat_id == 'changes':
        return ChatInfo(name=','.join(changes), type='channel')
    if chat_id == 'inbox':
        return ChatInfo(name=','.join(observed), type='dm')
    return ChatInfo(name='Room ' + chat_id, type='group')

group.platform(Platform(name='courier', label='Courier', available=lambda: True,
    connect=connect, disconnect=disconnect, send=register, get_chat_info=info))
plugin.include(group)
"""


class _PrivateClient(dict):
    def __init__(self):
        super().__init__(private=True)
        self.extra_events = {}

    def add_listener(self, callback, name):
        self.extra_events.setdefault(name, []).append(callback)

    def items(self):
        raise AssertionError("native value reached the wire encoder")


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_gateway_text_delivery(install, mode):
    manager = install(mode, _PACKAGE)
    assert not manager.failed_loads()
    entry = platform_registry.get("courier")
    assert entry is not None
    assert not entry.trusted_inbound and not entry.allowlist_suppresses_pairing
    client = _PrivateClient()
    config = PlatformConfig(enabled=True, extra={"client": client})
    adapter = platform_registry.create_adapter("courier", config)
    assert adapter is not None and adapter.config is config
    host = manager._running_plugin_host()
    assert (host is not None) == (mode == "host")
    pid = host.pid if host else os.getpid()
    assert (pid != os.getpid()) == (mode == "host")

    def rewire():
        wire_platform_handlers(
            adapter, client, snapshot_platform_factories(manager, "discord")
        )

    async def exercise():
        assert await adapter.connect(is_reconnect=True) and adapter.is_connected
        assert await adapter.get_chat_info("42") == {"name": "Room 42", "type": "group"}
        result = await adapter.send(
            "42", "hello", reply_to="8", metadata={"thread_id": "5", "client": client}
        )
        assert result.success and result.message_id == f"{pid}:42:5:8:hello"
        adapter._plugin_handlers_wired = {}
        rewire()
        rewire()
        (receive,) = client.extra_events["on_message"]
        dm = SimpleNamespace(
            channel=SimpleNamespace(id=42, type=SimpleNamespace(name="private")),
            author=SimpleNamespace(id=9, bot=False),
            id=13,
            content="hello",
            client=client,
        )
        await receive(dm)  # No authorization check: fail closed.
        adapter.set_authorization_check(
            lambda user, kind, chat: (user, kind, chat) == ("7", "dm", "42")
        )
        await receive(dm)
        dm.author.id = 7
        dm.author.bot = True
        await receive(dm)
        dm.author.bot = False
        dm.channel.type.name = "group"
        await receive(dm)
        dm.channel.type.name = "private"
        await receive(dm)
        inbox = await adapter.get_chat_info("inbox")
        assert inbox == {"name": f"{pid}:42:7:13:hello", "type": "dm"}
        graph = MSGraphWebhookAdapter(
            PlatformConfig(enabled=True, extra={"client_state": "fixture"})
        )
        graph._wire_plugin_handlers()
        graph.rewire_plugin_handlers()
        notice = {
            "id": "n1",
            "resource": "meetings/42",
            "resourceData": {"meetingId": "42"},
        }
        assert await graph._ingest_notification(notice) == "auth"
        notice["clientState"] = "fixture"
        assert await graph._ingest_notification(notice) == "accepted"
        assert await graph._ingest_notification(notice) == "duplicate"
        assert (await adapter.get_chat_info("changes"))["name"] == f"{pid}:n1:42"
        await adapter.disconnect()
        refused = await adapter.send("42", "again")
        assert not adapter.is_connected
        assert not refused.success and refused.error == "offline"

        assert manager.unload("courier")
        assert not manager.get_platform_handler_factories("discord")
        assert not manager.get_platform_handler_factories("msgraph_webhook")
        assert graph._notification_scheduler is None
        assert not client.extra_events.get("on_message")
        await receive(object())  # A stale listener must exit before touching the event.
        rewire()
        assert not client.extra_events.get("on_message")

    asyncio.run(exercise())
    assert platform_registry.get("courier") is None


def test_host_still_refuses_native_factory(install):
    manager = install(
        "host",
        """
def register(ctx):
    try:
        ctx.register_platform_handler('discord', lambda client, adapter: None)
    except RuntimeError as exc:
        assert 'register_platform_handler' in str(exc)
    else:
        raise AssertionError('raw listener was accepted')
    ctx.register_platform('courier', 'Courier', lambda config: config, lambda: True)
""",
    )
    (failure,) = manager.failed_loads()
    assert "register_platform()" in failure.error
    assert not manager.get_platform_handler_factories("discord")
    assert platform_registry.get("courier") is None


def test_direct_message_factory_close_calls_remove_listener():
    from hermes_cli.plugin_sdk.platform import DirectMessageFactory

    class _Bot:
        def __init__(self):
            self.listeners: list[tuple] = []
            self.removed: list[tuple] = []

        def add_listener(self, fn, name):
            self.listeners.append((fn, name))

        def remove_listener(self, fn, name):
            self.removed.append((fn, name))
            self.listeners.remove((fn, name))

    async def noop(_payload):
        return None

    bot = _Bot()
    factory = DirectMessageFactory(noop)
    factory(bot, SimpleNamespace())
    assert len(bot.listeners) == 1
    factory.close()
    assert bot.listeners == [] and len(bot.removed) == 1
    factory.close()
    assert len(bot.removed) == 1
