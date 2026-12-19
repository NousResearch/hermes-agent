"""Exercise SDK transports through the gateway's profile-scoped platform registry."""

import asyncio
import gc
import os
from collections.abc import Awaitable, Callable
from types import SimpleNamespace

import pytest

from approval import clarify_gateway
from gateway.config import PlatformConfig
from gateway.platform_registry import platform_registry
from gateway.platforms.msgraph_webhook import MSGraphWebhookAdapter
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.run_plugin_rewire import (
    snapshot_platform_factories,
    wire_platform_handlers,
)
from hermes_cli import plugins
from hermes_cli.plugin_validate import validate_plugin_dir

_MODES = ["in_process", "host"]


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
import asyncio
import os
import weakref
from hermes_sdk import Plugin
from hermes_sdk.platform import (
    ApprovalCard, ChatInfo, ClarifyCard, DirectMessage, GraphNotification, Inbound, Media, Outbound, Platform, Receipt,
)

plugin, group = Plugin(), Plugin()
live = weakref.WeakSet()
log = []


class Courier:
    def __init__(self, services):
        self.inbox = asyncio.Queue()
        self.listener = None
        live.add(self)

    async def connect(self, dispatch, *, report_failure, is_reconnect):
        self.dispatch, self.report = dispatch, report_failure
        self.listener = asyncio.get_running_loop().create_task(self.listen())
        return True

    async def listen(self):
        while True:
            text = await self.inbox.get()
            if text == 'drop':
                await self.report('socket lost', retryable=True)
                continue
            try:
                await self.dispatch(Inbound('room', 'u1', text, message_id='m1', thread_id='t'))
            except RuntimeError as exc:
                log.append(f'refused:{exc}')

    async def disconnect(self):
        if self.listener is not None:
            self.listener.cancel()

    async def send(self, message: Outbound) -> Receipt:
        card = message.payload
        if isinstance(card, ClarifyCard):
            return Receipt(True, message_id=f'{card.clarify_id}:{card.multi_select}:{card.choices[1]}')
        if isinstance(card, Media):
            return Receipt(True, message_id=f'{card.kind}:{card.source}')
        if isinstance(card, ApprovalCard):
            actions = ','.join(action for _, action, _ in card.actions)
            return Receipt(True, message_id=f'{os.getpid()}:card:{card.request_id}:{actions}')
        if message.chat_id == 'inbox':
            self.inbox.put_nowait(message.text)
        return Receipt(True, message_id=f'{os.getpid()}:{id(self)}:{message.thread_id}:{message.text}')

    async def get_chat_info(self, chat_id):
        names = {'log': ','.join(log), 'live': str(len(live)), 'inbox': ','.join(observed),
                 'changes': ','.join(changes)}
        return ChatInfo(names.get(chat_id, 'Room ' + chat_id), 'group')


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

def register(services):
    return Courier(services)

group.platform(Platform(name='courier', label='Courier', available=lambda: True, create=register, cards=True))
plugin.include(group)
"""


def _loaded(install, mode: str) -> tuple[plugins.PluginManager, int]:
    manager = install(mode, _PACKAGE)
    assert not manager.failed_loads()
    host = manager._running_plugin_host()
    assert (host is not None) == (mode == "host")
    pid = host.pid if host else os.getpid()
    assert (pid != os.getpid()) == (mode == "host")
    return manager, pid


def _adapter() -> BasePlatformAdapter:
    adapter = platform_registry.create_adapter("courier", PlatformConfig(enabled=True))
    assert isinstance(adapter, BasePlatformAdapter)
    return adapter


def _receipt(result: SendResult) -> list[str]:
    assert result.success and result.message_id is not None
    return result.message_id.split(":")


async def _until(probe: Callable[[], Awaitable[bool]]) -> None:
    for _ in range(500):
        if await probe():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition never held")


def _on_gateway_loop(monkeypatch: pytest.MonkeyPatch, loop: asyncio.AbstractEventLoop) -> None:
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: SimpleNamespace(_gateway_loop=loop))


@pytest.mark.parametrize("mode", _MODES)
def test_transport_dispatches_after_connect_and_loses_a_failed_connection(install, mode, monkeypatch):
    _, pid = _loaded(install, mode)
    adapter = _adapter()
    received = asyncio.Queue[MessageEvent]()
    failures: list[tuple[str | None, bool]] = []

    async def handle(event: MessageEvent) -> None:
        received.put_nowait(event)

    async def recover(failed: BasePlatformAdapter) -> None:
        failures.append((failed.fatal_error_message, failed.fatal_error_retryable))

    async def exercise() -> None:
        _on_gateway_loop(monkeypatch, asyncio.get_running_loop())
        adapter.set_message_handler(handle)
        adapter.set_fatal_error_handler(recover)
        assert await adapter.connect() and adapter.is_connected
        sent = await adapter.send("inbox", "hello", metadata={"thread_id": "5"})
        sender, _, thread, text = _receipt(sent)
        assert (sender, thread, text) == (str(pid), "5", "hello")
        event = await asyncio.wait_for(received.get(), 10)
        assert (event.text, event.message_id) == ("hello", "m1")
        assert (event.source.chat_id, event.source.user_id, event.source.thread_id) == ("room", "u1", "t")

        await adapter.send("inbox", "drop")
        await _until(lambda: asyncio.sleep(0, bool(failures)))
        assert failures == [("socket lost", True)] and not adapter.is_connected
        await adapter.send("inbox", "late")

        async def refused() -> bool:
            return (await adapter.get_chat_info("log"))["name"] != ""

        await _until(refused)
        assert (await adapter.get_chat_info("log"))["name"] == "refused:This platform connection has closed"
        assert received.empty()
        await adapter.disconnect()

    asyncio.run(exercise())


@pytest.mark.parametrize("mode", _MODES)
def test_each_adapter_owns_a_card_transport_until_it_is_dropped(install, mode):
    _, pid = _loaded(install, mode)
    adapters = [_adapter(), _adapter()]

    async def exercise() -> None:
        first, second = adapters
        card = await second.send_exec_approval("room", "echo ok", "sk", allow_session=False, request_id="r1")
        assert card.success and card.message_id == f"{pid}:card:r1:once,deny"
        image = await first.send_image("room", "https://example.invalid/letter.png")
        assert image.message_id == "image_url:https://example.invalid/letter.png"
        choices = ["one", "two"]
        clarify_gateway.register("q", "sk", "Which?", choices, multi_select=True)
        try:
            reply = await second.send_clarify("room", "Which?", choices, "q", "sk")
            assert reply.message_id == "q:True:two"
        finally:
            clarify_gateway.clear_session("sk")
        one, two = await first.send("room", "a"), await second.send("room", "b")
        assert _receipt(one)[1] != _receipt(two)[1]
        assert (await second.get_chat_info("live"))["name"] == "2"

    asyncio.run(exercise())
    adapters.pop(0)
    gc.collect()
    assert asyncio.run(adapters[0].get_chat_info("live"))["name"] == "1"


class _PrivateClient(dict):
    def __init__(self):
        super().__init__(private=True)
        self.extra_events = {}

    def add_listener(self, callback, name):
        self.extra_events.setdefault(name, []).append(callback)

    def items(self):
        raise AssertionError("native value reached the wire encoder")


@pytest.mark.parametrize("mode", _MODES)
def test_listeners_receive_only_authorized_events(install, mode):
    manager, pid = _loaded(install, mode)
    entry = platform_registry.get("courier")
    assert entry is not None
    assert not entry.trusted_inbound and not entry.allowlist_suppresses_pairing
    client = _PrivateClient()
    adapter = platform_registry.create_adapter(
        "courier", PlatformConfig(enabled=True, extra={"client": client})
    )
    assert adapter is not None

    def rewire():
        wire_platform_handlers(
            adapter, client, snapshot_platform_factories(manager, "discord")
        )

    async def exercise():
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
        assert (await adapter.get_chat_info("inbox"))["name"] == f"{pid}:42:7:13:hello"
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

        assert manager.unload("courier")
        assert not manager.get_platform_handler_factories("discord")
        assert not manager.get_platform_handler_factories("msgraph_webhook")
        assert graph._notification_scheduler is None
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
