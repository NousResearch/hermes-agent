"""Exercise SDK transports through the gateway's profile-scoped platform registry."""

import asyncio
import gc
import json
import os
import re
from types import SimpleNamespace

import pytest

from approval import clarify_gateway
from gateway.config import PlatformConfig
from gateway.platform_registry import platform_registry
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from hermes_cli import plugins
from hermes_cli.plugin_validate import validate_plugin_dir
from tests.waiting import async_wait_until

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
    ApprovalCard, ChatInfo, ClarifyCard, Inbound, Media, Outbound, Platform, Receipt,
)

plugin, group = Plugin(), Plugin()
live = weakref.WeakSet()
log = []


class Courier:
    accepts = True

    def __init__(self, services):
        self.services = services
        self.inbox = asyncio.Queue()
        self.listener = None
        live.add(self)

    async def connect(self, dispatch, *, report_failure, is_reconnect):
        self.dispatch, self.report = dispatch, report_failure
        self.listener = asyncio.get_running_loop().create_task(self.listen())
        return self.accepts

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
        if chat_id == 'state':
            self.services.state.set('seen', (self.services.state.get('seen') or 0) + 1)
            return ChatInfo(str(self.services.state.get('seen')), 'group')
        names = {'log': ','.join(log), 'live': str(len(live))}
        return ChatInfo(names.get(chat_id, 'Room ' + chat_id), 'group')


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
    pid = host.info["pid"] if host else os.getpid()
    assert (pid != os.getpid()) == (mode == "host")
    return manager, pid


def _adapter() -> BasePlatformAdapter:
    adapter = platform_registry.create_adapter("courier", PlatformConfig(enabled=True))
    assert isinstance(adapter, BasePlatformAdapter)
    return adapter


def _receipt(result: SendResult) -> list[str]:
    assert result.success and result.message_id is not None
    return result.message_id.split(":")


def _on_gateway_loop(monkeypatch: pytest.MonkeyPatch, loop: asyncio.AbstractEventLoop) -> None:
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: SimpleNamespace(_gateway_loop=loop))


@pytest.mark.parametrize("mode", _MODES)
def test_transport_dispatches_after_connect_and_loses_a_failed_connection(install, mode, monkeypatch):
    manager, pid = _loaded(install, mode)
    entry = platform_registry.get("courier")
    assert entry and not entry.trusted_inbound and not entry.allowlist_suppresses_pairing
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
        await async_wait_until(lambda: failures, what="lost socket reported")
        assert failures == [("socket lost", True)] and not adapter.is_connected
        await adapter.send("inbox", "late")

        async def refused() -> bool:
            return (await adapter.get_chat_info("log"))["name"] != ""

        await async_wait_until(refused, what="late dispatch refused")
        assert (await adapter.get_chat_info("log"))["name"] == "refused:This platform connection has closed"
        assert received.empty()
        await adapter.disconnect()

    asyncio.run(exercise())
    assert manager.unload("courier") and platform_registry.get("courier") is None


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


_REPLIES = """
import json
from hermes_sdk import Plugin
from hermes_sdk.platform import ChatInfo, Platform, Receipt

plugin = Plugin()


class Inbox:
    def __init__(self, services):
        self.respond = None

    async def connect(self, dispatch, *, report_failure, is_reconnect, respond_card=None):
        self.old, self.respond = self.respond, respond_card
        return True

    async def disconnect(self):
        pass

    async def send(self, message):
        if message.chat_id == 'undeliverable':
            return Receipt(False, error='not sent')
        return Receipt(True, message_id='rendered')

    async def get_chat_info(self, chat_id):
        if chat_id == 'ready':
            return ChatInfo(str(callable(self.respond)), 'group')
        from hermes_sdk.platform import CardResponse
        data = json.loads(chat_id)
        reply = self.old if data.pop('old', False) else self.respond
        if 'selection' in data:
            data['selection'] = tuple(data['selection'])
        return ChatInfo(str(await reply(CardResponse(**data))), 'group')


plugin.platform(Platform(name='courier', label='Courier', available=lambda: True, create=Inbox, cards=True))
"""


_CARD_KEY = "agent:main:courier:group:room:t"


async def _press(adapter, **changes):
    data = {"kind": "approval", "session_key": _CARD_KEY, "prompt_id": "b", "chat_id": "room",
            "thread_id": "t", "user_id": "reviewer", "choice": "once", **changes}
    return (await adapter.get_chat_info(json.dumps(data)))["name"]


@pytest.mark.parametrize("mode", _MODES)
def test_card_response_settles_only_the_rendered_request(install, mode, monkeypatch):
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry

    manager = install(mode, _REPLIES)
    assert not manager.failed_loads()
    assert (manager._running_plugin_host() is not None) == (mode == "host")
    adapter = _adapter()
    key = _CARD_KEY
    a, b = (_ApprovalEntry({"command": "example", "request_id": rid}) for rid in ("a", "b"))
    for entry in (a, b):
        entry.authority = {"chat_type": "group", "requester_id": "owner", "approvers": ["reviewer", "blocked"]}
    monkeypatch.setitem(gate._gateway_queues, key, [a, b])

    async def exercise():
        loop = asyncio.get_running_loop()
        _on_gateway_loop(monkeypatch, loop)
        assert await adapter.connect()
        try:
            assert (await adapter.get_chat_info("ready"))["name"] == "True"
            for rid in ("a", "b"):
                assert (await adapter.send_exec_approval("room", "example", key, metadata={"thread_id": "t"},
                                                        request_id=rid, allow_session=False)).success
            assert await _press(adapter) == "refused"  # no gateway authorization check
            adapter.set_authorization_check(lambda user, scope, chat, *, thread_id=None:
                                            asyncio.get_running_loop() is loop and user != "blocked"
                                            and (scope, chat, thread_id) == ("group", "room", "t"))
            for change in ({"chat_id": "other"}, {"thread_id": "other"}, {"choice": "always"},
                           {"user_id": "visitor"}, {"user_id": "blocked"}, {"selection": [0]},
                           {"prompt_id": ""}, {"session_key": "other"}):
                assert await _press(adapter, **change) == "refused"
            with monkeypatch.context() as bots:
                bots.setitem(adapter.config.extra, "bot_users", ["reviewer"])
                assert await _press(adapter) == "refused"
            assert not a.event.is_set() and not b.event.is_set()
            gate.restrict_gateway_approval_card_to_deny(key, "b")
            assert await _press(adapter) == "refused"
            gate.restrict_gateway_approval_card_to_deny(key, "b", restricted=False)
            assert await _press(adapter) == "resolved"
            assert b.result == "once" and not a.event.is_set()
            assert await _press(adapter) == "refused"
            assert not a.event.is_set()
            assert await _press(adapter, prompt_id="a", choice="deny") == "resolved"
            assert a.result == "deny"
        finally:
            await adapter.disconnect()

    asyncio.run(exercise())


@pytest.mark.parametrize("mode", _MODES)
def test_card_response_clarification_and_connection_lifetime(install, mode, monkeypatch):
    assert not install(mode, _REPLIES).failed_loads()
    adapter = _adapter()
    choices = ["alpha, beta", "gamma"]
    authority = {"requester_id": "owner", "approvers": ["reviewer"], "chat_type": "group"}

    async def ask(multi):
        entry = clarify_gateway.register("q", _CARD_KEY, "Pick", choices, multi_select=multi, authority=authority)
        result = await adapter.send_clarify("room", "Pick", choices, "q", _CARD_KEY, {"thread_id": "t"})
        assert result.success
        return entry

    async def choose(*indices, **changes):
        return await _press(adapter, kind="clarify", prompt_id="q", choice=None, selection=indices, **changes)

    async def exercise():
        _on_gateway_loop(monkeypatch, asyncio.get_running_loop())
        adapter.set_authorization_check(lambda *args, **kwargs: True)
        assert await adapter.connect()
        try:
            question = await ask(True)
            assert await _press(adapter, kind="clarify", prompt_id="q", selection=[0]) == "refused"
            assert await choose(0, user_id="visitor") == "refused"
            for indices in ((), (-1,), (2,), (True,), (1, 1)):
                assert await choose(*indices) == "refused"
            assert not question.event.is_set()
            assert await choose(1, 0) == "resolved"
            assert json.loads(question.response) == ["gamma", "alpha, beta"]
            assert await choose(0) == "refused"
            clarify_gateway.clear_session(_CARD_KEY)
            question = await ask(False)
            assert await choose(0, 1) == "refused"
            assert await adapter.connect(is_reconnect=True)
            assert await choose(1) == "refused"  # the new connection never sent this card
            assert await choose(1, old=True) in ("refused", "None")
            assert not question.event.is_set()
            assert (await adapter.send_clarify("room", "Pick", choices, "q", _CARD_KEY, {"thread_id": "t"})).success
            assert await choose(1) == "resolved"
            assert question.response == "gamma"
        finally:
            clarify_gateway.clear_session(_CARD_KEY)
            await adapter.disconnect()

    asyncio.run(exercise())


def test_card_response_rechecks_route_and_admission_for_a_live_waiter(install, monkeypatch, tmp_path):
    from approval import context, gate
    from approval.gateway_wait import _await_gateway_decision

    assert not install("in_process", _REPLIES).failed_loads()
    adapter = _adapter()
    adapter.set_authorization_check(lambda *args, **kwargs: True)
    monkeypatch.setattr(context, "_get_approval_timeout", lambda: 15)
    monkeypatch.setattr(context, "exec_prompt_authority", lambda: {"chat_type": "group", "approvers": ["*"]})
    runner = SimpleNamespace(config=SimpleNamespace(multiplex_profiles=True), _primary_profile_name="default",
                             _transport_owner=lambda source: None, _owning_profile=lambda *args: (True, None),
                             _resolve_profile_home_for_source=lambda source: tmp_path,
                             _profile_name_for_source=lambda *args, **kwargs: "other")
    monkeypatch.setattr(adapter, "gateway_runner", runner)

    async def exercise():
        assert await adapter.connect()
        loop = asyncio.get_running_loop()
        notices = asyncio.Queue()

        def notify(data):
            loop.call_soon_threadsafe(notices.put_nowait, data)

        wait = asyncio.create_task(asyncio.to_thread(_await_gateway_decision, _CARD_KEY, notify,
                                                     {"command": "example"}, coalesce=False))
        try:
            rid = (await asyncio.wait_for(notices.get(), 10))["request_id"]
            assert await _press(adapter, prompt_id=rid, choice="deny") == "refused"  # not sent yet
            assert (await adapter.send_exec_approval("room", "example", _CARD_KEY, request_id=rid,
                                                    metadata={"thread_id": "t"})).success
            assert await _press(adapter, prompt_id=rid) == "refused"  # different runtime profile
            runner._profile_name_for_source = lambda *args, **kwargs: None
            with monkeypatch.context() as denied:
                denied.setattr(adapter, "_admits", lambda *args: False)
                assert await _press(adapter, prompt_id=rid) == "refused"
            assert gate.has_pending_request(_CARD_KEY, rid)
            assert await _press(adapter, prompt_id=rid) == "resolved"
            assert (await wait)["choice"] == "once"
        finally:
            gate.unregister_gateway_notify(_CARD_KEY)
            await adapter.disconnect()
            await wait

    asyncio.run(exercise())


def test_card_response_requires_opt_in_and_successful_delivery(install):
    assert not install("in_process", _REPLIES).failed_loads()
    adapter = _adapter()
    adapter.set_authorization_check(lambda *args, **kwargs: True)
    choices = ["first", "second"]

    async def exercise():
        assert await adapter.connect()
        try:
            pending = clarify_gateway.register("q", _CARD_KEY, "Pick", choices,
                                               authority={"chat_type": "group", "approvers": ["*"]})
            tap = {"kind": "clarify", "prompt_id": "q", "choice": None, "selection": [0]}
            assert not (await adapter.send_clarify("undeliverable", "Pick", choices, "q", _CARD_KEY,
                                                   {"thread_id": "t"})).success
            assert await _press(adapter, chat_id="undeliverable", **tap) == "refused"
            assert (await adapter.send_clarify("room", "Pick", choices, "q", _CARD_KEY, {"thread_id": "t"})).success
            await adapter.disconnect()
            assert await _press(adapter, **tap) == "refused"
            assert not pending.event.is_set()
        finally:
            clarify_gateway.clear_session(_CARD_KEY)
            if adapter.is_connected:
                await adapter.disconnect()

    asyncio.run(exercise())


def test_card_response_not_offered_to_non_card_platform(install):
    assert not install("in_process", _REPLIES.replace("cards=True", "cards=False")).failed_loads()
    adapter = _adapter()

    async def exercise():
        assert await adapter.connect()
        try:
            assert (await adapter.get_chat_info("ready"))["name"] == "False"
        finally:
            await adapter.disconnect()

    asyncio.run(exercise())


def test_card_response_binds_only_known_waiters_and_original_selection_mode(monkeypatch):
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    from gateway.platforms.plugin_cards import CardReplies
    from hermes_sdk.platform import ClarifyCard

    entry = _ApprovalEntry({"request_id": "a"})
    entry.authority = None
    monkeypatch.setitem(gate._gateway_queues, _CARD_KEY, [entry])
    assert gate.pending_card_target(_CARD_KEY, "a") is None
    question = clarify_gateway.register("q", _CARD_KEY, "Pick", ["one", "two"])
    try:
        assert CardReplies.target(ClarifyCard(_CARD_KEY, "q", ("one", "two"), True)) is None
        assert CardReplies.target(ClarifyCard(_CARD_KEY, "q", ("one", "two"), False)) is question.event
    finally:
        clarify_gateway.clear_session(_CARD_KEY)


def test_a_connected_hosted_transport_outlives_a_plugin_reload(install):
    """Adapters whose code did not change stay up when any plugin is installed, updated or toggled."""
    manager, _ = _loaded(install, "host")
    host = manager._running_plugin_host()
    adapter, first_load = _adapter(), host._loads["courier"]

    async def exercise() -> None:
        assert await adapter.connect()
        before = _receipt(await adapter.send("room", "one"))
        for seen in ("1", "2"):
            plugins.discover_plugins(force=True)
            assert (await adapter.get_chat_info("state"))["name"] == seen  # the services it was built with
        after = _receipt(await adapter.send("room", "two"))
        assert before[:2] == after[:2] and after[-1] == "two"
        assert list(host._held) == [("courier", first_load)]
        await adapter.disconnect()
        await async_wait_until(lambda: not host._held, what="the old load ended with its last object")
        refused = _adapter()  # referenced below as the gateway's retry queue may do
        refused.transport.accepts = False
        assert not await refused.connect()
        await refused.disconnect()  # what the gateway does after a failed connect
        assert (await refused.send("room", "last words")).success  # until its load is unloaded
        plugins.discover_plugins(force=True)
        await async_wait_until(lambda: not host._held, what="no load is kept for a transport that never connected")
        with pytest.raises(LookupError, match="was released"):
            await refused.send("room", "late")
        assert await _adapter().connect()

    asyncio.run(exercise())


def test_public_sdk_version_and_transport_api() -> None:
    from hermes_sdk import API_VERSION, Plugin, platform

    assert isinstance(API_VERSION, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?", API_VERSION)

    assert callable(Plugin.platform) and not hasattr(Plugin, "platform_handler")
    assert not any(hasattr(platform, name) for name in ("DirectMessage", "GraphNotification", "PlatformHandler"))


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
