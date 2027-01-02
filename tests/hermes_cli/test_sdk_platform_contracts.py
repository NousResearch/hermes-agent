"""A platform plugin's own settings, environment names, sends and optional transport methods, through the
gateway's registry, config loader and delivery paths. Every test runs in both plugin isolation modes."""

import asyncio
import json
import os
import queue
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from cron import scheduler_delivery, scheduler_delivery_standalone
from gateway.config import Platform, PlatformConfig, load_gateway_config
from gateway.delivery import DeliveryRouter, DeliveryTarget, PartialDeliveryError
from gateway.outbound.send import _send_to_platform, send_message_tool
from gateway.outbound.targets import entry_parsed_target
from gateway.platform_registry import platform_registry
from gateway.platforms._shared import NONE, PARTIAL, UNCERTAIN, delivery_state
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, ProcessingOutcome
from gateway.platform_adapter import Receipt
from gateway.platforms.plugin import PluginAdapter, credential_digest, send_result
from gateway.run import GatewayRunner, _own_policy_open_startup_violation
from gateway.run_turn import GatewayTurnMixin
from gateway.run_turn_progress import GatewayTurnProgressMixin
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from hermes_cli import plugins
from hermes_cli.gateway_setup_wizard import _platform_status
from hermes_cli.plugin_sdk import cli
from hermes_cli.plugins_manifest import PluginManifest
from hermes_cli.web_routers.messaging import _platform_enablement
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.waiting import async_wait_until
from tools.schemas import get_tool_definitions

_BEACON = '''
import asyncio, json, os
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.platform import (
    ChatInfo, Inbound, Platform, PlatformSettings, PlatformTraits, Receipt, SendPolicy,
)

plugin = Plugin()
log = []


class Beacon:
    def __init__(self, services, settings):
        self.services, self.settings = services, settings

    async def connect(self, dispatch, *, report_failure, is_reconnect, report_status, authorized):
        self.dispatch, self.status, self.authorized = dispatch, report_status, authorized
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return ChatInfo(json.dumps(log), "group")

    async def send(self, message):
        log.append([message.text, dict(message.metadata or {}), message.interim,
                    getattr(message.payload, "is_voice", None)])
        if message.chat_id == "settings":
            home = self.settings.home_channel
            return Receipt(True, message_id=json.dumps({
                "pid": os.getpid(), "token": self.settings.token, "room": self.settings.extra["room"],
                "tags": self.settings.extra["tags"], "home": [home.chat_id, home.name, home.thread_id],
                "same": self.services.settings.platform("beacon") == self.settings}))
        if message.chat_id == "inbound":
            await self.dispatch(Inbound(
                "room", "u1", "/stop", chat_type="group", user_id_alt="alt", allow_gateway_control=False,
                reply_expected=False, channel_prompt="Be brief", reply_to="m0", reply_to_text="before",
                reply_to_author_id="bot", is_own_message=True))
        if message.chat_id == "status":
            await self.status(*json.loads(message.text))
        if message.chat_id == "authorized":
            return Receipt(True, message_id=str(await self.authorized(message.text, "group", "room")))
        if message.chat_id == "cut" and len(message.text) > 24:
            return Receipt(False, error="read timed out", delivered_ids=("head",), delivered_text=message.text[:12])
        if message.chat_id == "receipt":
            return Receipt(**json.loads(message.text))
        return Receipt(True, message_id="sent")

    async def edit(self, chat_id, message_id, text, *, final):
        log.append(["edit", chat_id, message_id, text, final])
        if chat_id == "lost-ack":
            return Receipt(False, error="connection reset", uncertain=True)
        if chat_id == "flaky" and sum(row[0] == "edit" for row in log) < 3:
            return Receipt(False, error="connection reset", uncertain=True)
        if chat_id == "cut-edit":
            return Receipt(False, error="too long", delivered_ids=(message_id, "m2"), delivered_text=text[:20])
        return Receipt(text != "locked" and chat_id != "refused-edit", error="locked")

    async def delete(self, chat_id, message_id):
        log.append(["delete", chat_id, message_id])
        return True

    async def typing(self, chat_id, active, *, thread_id):
        log.append(["typing", chat_id, active, thread_id])

    async def processing_started(self, chat_id, message_id):
        log.append(["started", chat_id, message_id])

    async def processing_finished(self, chat_id, message_id, outcome):
        log.append(["finished", chat_id, message_id, outcome])


def configured(services, settings: PlatformSettings):
    # Reading its own settings here must not start the same check again.
    assert services.settings.platform("beacon").extra["room"] == settings.extra["room"]
    return bool(settings.token)


async def deliver(services, message, settings):
    media = message.payload
    if media is not None and message.chat_id in ("taken", "taken-id", "lost"):
        return Receipt(False, error="file not sent", never_sent=True)
    if message.chat_id in ("taken", "taken-id"):
        return Receipt(False, message_id="t1" if message.chat_id == "taken-id" else None, final=False)
    if message.chat_id == "lost":
        return Receipt(False, error="no answer", uncertain=True)
    if message.chat_id == "ids":
        return Receipt(True, delivered_ids=tuple(message.text.split()))
    if message.text == "refuse":
        return Receipt(False, error="refused", never_sent=True)
    if media is not None and media.source.endswith("bad.png"):
        return Receipt(False, error="too large")
    kind = "text" if media is None else f"{media.kind}:{media.is_voice}"
    return Receipt(True, message_id=f"{os.getpid()}:{settings.token}:{message.chat_id}:{message.thread_id}:{kind}")


def setup(ctx):
    token = ctx.ui.ask("Token")
    ctx.echo(f"{ctx.plugin_id} saw {token}")


plugin.platform(Platform(
    name="beacon", label="Beacon", available=lambda services, settings: bool(settings.extra["room"]), create=Beacon,
    configured=configured, seed=lambda services: {"room": os.environ.get("BEACON_ROOM", "seeded")},
    home_channel_env="BEACON_HOME", allowed_users_env="BEACON_USERS", allow_bots_env="BEACON_BOTS",
    group_allowed_chats_env="BEACON_CHATS", dm_policy_env="BEACON_DM", group_policy_env="BEACON_GROUP",
    access_policy=True, allowlist_suppresses_pairing=True, credential=lambda services, settings: settings.token,
    standalone_send=deliver, send_policy=SendPolicy(all_sends=True, while_disabled=True, max_length=50),
    parse_target=lambda ref: (ref[1:], "7") if ref.startswith("#") else None, setup=setup,
    traits=PlatformTraits(max_message_length=900, display_tier="low", supports_message_editing=False,
                          command_prefix="!", listen_port=("port", 8123)),
))

@plugin.tool()
def beacon_settings(ctx: ToolCall, name: str) -> str:
    """Read a platform."""
    try:
        return json.dumps(ctx.services.settings.platform(name).extra["room"])
    except ValueError as error:
        return f"refused: {error}"

@plugin.tool()
def beacon_limit(ctx: ToolCall) -> str:
    """Read the inbound limit."""
    return str(ctx.services.media.max_inbound_bytes())
'''

# Written against the earlier contract: no settings, no optional methods, no environment names.
_PLAIN = '''
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.platform import ChatInfo, Platform, Receipt

plugin = Plugin()


class Plain:
    def __init__(self, services, retries=3):
        self.retries = retries

    async def connect(self, dispatch, *, report_failure, is_reconnect):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return ChatInfo("Plain", "dm")

    async def send(self, message):
        return Receipt(True, message_id=str(self.retries))


plugin.platform(Platform(name="plain", label="Plain", available=lambda services: True, create=Plain))
'''

# Two platforms that share one seed, which reads both; no send policy on one, a files-only policy on the other.
_PAIR = '''
import json, os
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.platform import ChatInfo, Platform, PlatformTraits, Receipt, SendPolicy

plugin = Plugin()
seeds, sent = [], []


class Pair:
    def __init__(self, services):
        pass

    async def connect(self, dispatch, *, report_failure, is_reconnect):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return ChatInfo(json.dumps(sent), "group")

    async def send(self, message):
        sent.append(["live", len(message.text), None if message.payload is None else message.payload.kind])
        return Receipt(True, message_id=json.dumps([message.thread_id, dict(message.metadata or {})]))


def seed(services):
    seeds.append(1)
    return {"peers": [services.settings.platform(name).token for name in ("left", "right")]}


async def deliver(services, message):
    sent.append(["standalone", len(message.text), None if message.payload is None else message.payload.kind])
    return Receipt(True, message_id=json.dumps(dict(message.metadata or {})))


for name, policy in (("left", None), ("right", SendPolicy(media=True, max_length=100))):
    plugin.platform(Platform(
        name=name, label=name, available=lambda: "PAIR_OFF" not in os.environ, create=Pair, seed=seed,
        configured=lambda services, settings: bool(settings.token), standalone_send=deliver, send_policy=policy,
        traits=PlatformTraits(max_message_length=400)))


@plugin.tool()
def pair_settings(ctx: ToolCall, name: str) -> str:
    """Read a platform."""
    seeds.clear()
    found = ctx.services.settings.platform(name)
    return json.dumps([found.enabled, list(found.extra["peers"]), len(seeds)])
'''

_PAIR_OWN = {"left": {"token": "l"}, "right": {"token": "r"}}
_OWN = {"beacon": {"enabled": True, "token": "s3cret", "tags": ["a", "b"]}}

# A transport that answers each chat's toolsets itself; ``_PLAIN``'s has no such method.
_ROOMS = '''
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.platform import ChatInfo, Platform, Receipt

plugin = Plugin()
ANSWERS = {"plain": None, "quiet": [], "scoped": ["web"], "own": ("room-tools", "desk"),
           "wide": ["web", "terminal", "no_mcp"], "text": "web", "mixed": ["web", 7],
           "mapping": {"web": True}}


@plugin.tool(toolset="room-tools", default_platforms=("rooms",))
def room_members(call: ToolCall) -> str:
    "List the members of this room."
    return "ann"


class Rooms:
    def __init__(self, services):
        pass

    async def connect(self, dispatch, *, report_failure, is_reconnect):
        return True

    async def disconnect(self):
        pass

    async def send(self, message):
        return Receipt(True)

    async def get_chat_info(self, chat_id):
        return ChatInfo("Room", "group")

    def toolsets_for_chat(self, chat_id, chat_type):
        return ["file"] if chat_type == "dm" else ANSWERS[chat_id]


plugin.platform(Platform(name="rooms", label="Rooms", available=lambda: True, create=Rooms,
                         limits_chats=True))
'''

# Transport shapes around the declaration: complete, delegated, __init__-assigned, undeclared,
# and two non-using shapes that fail the base protocol check (they must keep building).
_ROOMS_SHAPES = '''
from hermes_sdk import Plugin
from hermes_sdk.platform import ChatInfo, Platform, Receipt

plugin = Plugin()


class _Base:
    def __init__(self, services):
        pass

    async def connect(self, dispatch, *, report_failure, is_reconnect):
        return True

    async def disconnect(self):
        pass

    async def send(self, message):
        return Receipt(True)

    async def get_chat_info(self, chat_id):
        return ChatInfo("Room", "group")


class NoInfo(_Base):
    def toolsets_for_chat(self, chat_id, chat_type):
        return []


class _Inner(_Base):
    def toolsets_for_chat(self, chat_id, chat_type):
        return []


class Wrap(_Base):
    def __init__(self, services):
        self._inner = _Inner(services)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._inner, name)


class Init(_Base):
    def __init__(self, services):
        self.toolsets_for_chat = lambda chat_id, chat_type: []


class Undeclared(_Base):
    def toolsets_for_chat(self, chat_id, chat_type):
        return ["web"]


class PlainNoInfo:
    def __init__(self, services):
        pass

    async def connect(self, dispatch, *, report_failure, is_reconnect):
        return True

    async def disconnect(self):
        pass

    async def send(self, message):
        return Receipt(True)


class _PlainInner(_Base):
    pass


class PlainProxy:
    def __init__(self, services):
        self._inner = _PlainInner(services)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._inner, name)


class _DelegatedInner(_Base):
    def toolsets_for_chat(self, chat_id, chat_type):
        return []


class Permissive:
    """Answers every public name through __getattr__: the method is reachable only through the
    delegation and the platform never declared, and the base builds it."""

    def __init__(self, services):
        self._inner = _DelegatedInner(services)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._inner, name)


class AsyncAnswer(_Base):
    async def toolsets_for_chat(self, chat_id, chat_type):
        return ["web"]


plugin.platform(Platform(name="noinfo", label="NoInfo", available=lambda: True, create=NoInfo,
                         limits_chats=True))
plugin.platform(Platform(name="wrap", label="Wrap", available=lambda: True, create=Wrap,
                         limits_chats=True))
plugin.platform(Platform(name="init", label="Init", available=lambda: True, create=Init,
                         limits_chats=True))
plugin.platform(Platform(name="undeclared", label="Undeclared", available=lambda: True,
                         create=Undeclared))
plugin.platform(Platform(name="plain-noinfo", label="PlainNoInfo", available=lambda: True,
                         create=PlainNoInfo))
plugin.platform(Platform(name="plain-proxy", label="PlainProxy", available=lambda: True,
                         create=PlainProxy))
plugin.platform(Platform(name="permissive", label="Permissive", available=lambda: True,
                         create=Permissive))
plugin.platform(Platform(name="async-answer", label="AsyncAnswer", available=lambda: True,
                         create=AsyncAnswer, limits_chats=True))
'''


@pytest.fixture(params=["in_process", "host"])
def load(tmp_path, monkeypatch, request):
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("BEACON_ROOM", "lobby")
    monkeypatch.setenv("BEACON_HOME", "h1")
    monkeypatch.setenv("BEACON_HOME_THREAD_ID", "t1")

    def start(platforms: dict | None = None, **sources: str) -> plugins.PluginManager:
        home = _home_with_plugins(tmp_path, monkeypatch, {"beacon": _BEACON, "plain": _PLAIN, **sources},
                                  isolation=request.param)
        path = home / "config.yaml"
        path.write_text(yaml.safe_dump({
            **yaml.safe_load(path.read_text()), "platforms": _OWN if platforms is None else platforms,
            "gateway": {"max_inbound_media_bytes": 4096}}))
        manager = plugins.get_plugin_manager()
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        assert (manager._running_plugin_host() is not None) == (request.param == "host")
        return manager

    yield start
    manager = plugins.get_plugin_manager()
    manager.unload()
    if host := manager._running_plugin_host():
        host.shutdown()


def _config() -> PlatformConfig:
    return load_gateway_config().platforms[Platform("beacon")]


def _adapter(config: PlatformConfig | None = None) -> PluginAdapter:
    adapter = platform_registry.create_adapter("beacon", config or _config())
    assert isinstance(adapter, PluginAdapter)
    return adapter


async def _log(adapter: BasePlatformAdapter) -> list:
    return json.loads((await adapter.get_chat_info("log"))["name"])


def _serve(monkeypatch: pytest.MonkeyPatch) -> None:
    loop = asyncio.get_running_loop()
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: SimpleNamespace(_gateway_loop=loop))


def _tool(name: str, args: dict) -> str:
    from tools.registry import registry

    return registry.dispatch(name, args)


def test_transport_reads_its_own_settings_with_environment_values_and_no_other_platform(load):
    manager = load({**_OWN, "plain": {"enabled": True, "token": "other"}})
    adapter = _adapter()
    host = manager._running_plugin_host()
    seen = json.loads(asyncio.run(adapter.send("settings", "")).message_id)
    assert seen == {"pid": host.info["pid"] if host else os.getpid(), "token": "s3cret", "room": "lobby",
                    "tags": ["a", "b"], "home": ["h1", "Home", "t1"], "same": True}
    assert _tool("beacon_settings", {"name": "beacon"}) == '"lobby"'
    for name in ("plain", "telegram", "missing"):
        assert _tool("beacon_settings", {"name": name}).startswith("refused: This plugin has not registered")
    assert _tool("beacon_limit", {}) == "4096"
    assert "s3cret" not in repr(platform_registry.get("beacon"))

    entry = platform_registry.get("beacon")
    assert entry.check_fn() and entry.is_connected(_config()) and not entry.is_connected(
        PlatformConfig(enabled=True, extra={"room": "lobby"}))
    assert entry.cron_deliver_env_var == "BEACON_HOME"


def test_an_unconfigured_platform_stays_off(load):
    load({})
    assert Platform("beacon") not in load_gateway_config().platforms
    assert _tool("beacon_settings", {"name": "beacon"}) == '"lobby"'


def test_plain_platform_keeps_the_earlier_contract(load):
    load()
    entry = platform_registry.get("plain")
    assert entry.check_fn() and entry.is_connected is None and entry.standalone_sender_fn is None
    assert (entry.allowed_users_env, entry.allow_all_env, entry.own_policy_env, entry.setup_fn) == ("", "", None, None)
    assert entry.max_message_length == 0 and entry.emoji == "🔌" and not entry.allowlist_suppresses_pairing
    adapter = platform_registry.create_adapter("plain", PlatformConfig(enabled=True))
    assert type(adapter) is PluginAdapter
    # Core asks whether an adapter overrides these before it relies on them.
    for method in ("edit_message", "delete_message", "send_typing", "on_processing_start"):
        assert getattr(type(adapter), method) is getattr(BasePlatformAdapter, method)

    async def exercise() -> None:
        assert await adapter.connect()
        assert (await adapter.send("c", "x")).message_id == "3"
        await adapter.disconnect()

    asyncio.run(exercise())


def test_environment_policy_gates_intake_and_open_still_needs_an_opt_in(load, monkeypatch):
    load()
    entry = platform_registry.get("beacon")
    assert entry.own_policy_env == ("BEACON_DM", "BEACON_GROUP")
    assert (entry.allowed_users_env, entry.allow_all_env, entry.allow_bots_env, entry.group_allowed_chats_env) == (
        "BEACON_USERS", "BEACON_ALLOW_ALL_USERS", "BEACON_BOTS", "BEACON_CHATS")
    assert entry.allowlist_suppresses_pairing and not entry.trusted_inbound

    unset = _adapter()
    assert (unset._dm_policy, unset._group_policy) == ("pairing", "pairing")
    assert unset._is_dm_intake_allowed("ann") and not unset._is_dm_allowed("ann")
    assert not unset._is_group_allowed("room", "ann")

    monkeypatch.setenv("BEACON_DM", "allowlist")
    monkeypatch.setenv("BEACON_GROUP", "allowlist")
    gated = _adapter()
    assert not gated._is_dm_intake_allowed("ann") and not gated._is_group_allowed("room", "ann")
    monkeypatch.setenv("BEACON_USERS", "ann, bob")
    monkeypatch.setenv("BEACON_CHATS", "room")
    assert gated._is_dm_intake_allowed("ann") and not gated._is_dm_intake_allowed("eve")
    assert gated._is_group_allowed("room", "eve") and not gated._is_group_allowed("den", "ann")

    listed = _config()
    listed.extra.update(allow_from=["zoe"], group_allow_from=[])
    settings_win = _adapter(listed)
    assert settings_win._is_dm_intake_allowed("zoe") and not settings_win._is_dm_intake_allowed("ann")
    assert not settings_win._is_group_allowed("room", "ann")

    monkeypatch.setenv("BEACON_DM", "open")
    assert not _adapter()._is_dm_intake_allowed("eve")
    violation = _own_policy_open_startup_violation(load_gateway_config())
    assert violation == "beacon: open policy without allow-all opt-in"
    monkeypatch.setenv("BEACON_ALLOW_ALL_USERS", "true")
    assert _adapter()._is_dm_intake_allowed("eve")
    assert _own_policy_open_startup_violation(load_gateway_config()) is None


def test_inbound_fields_metadata_and_optional_methods_round_trip(load, monkeypatch, tmp_path):
    load()
    monkeypatch.setenv("BEACON_GROUP", "allowlist")
    monkeypatch.setenv("BEACON_CHATS", "room")
    adapter = _adapter()
    received: list[MessageEvent] = []

    async def handle(event: MessageEvent) -> None:
        received.append(event)

    async def exercise() -> None:
        _serve(monkeypatch)
        adapter.set_message_handler(handle)
        assert await adapter.connect()
        await adapter.send("inbound", "go", metadata={"thread_id": "9", "job_id": "j1", "_interim_send": True,
                                                      "handle": object()})
        await async_wait_until(lambda: received, what="inbound message")
        event = received[0]
        assert event.source.user_id_alt == "alt" and event.allow_gateway_control is False
        assert (event.reply_expected, event.channel_prompt) == (False, "Be brief")
        assert (event.reply_to_message_id, event.reply_to_text, event.reply_to_author_id) == ("m0", "before", "bot")
        assert event.reply_to_is_own_message is True
        await adapter.send_voice("c", "/tmp/note.ogg")
        await adapter.send_voice("c", "/tmp/song.mp3", is_voice=False)
        await adapter.play_tts("c", "/tmp/reply.mp3")
        voices = [row[3] for row in await _log(adapter) if len(row) == 4 and isinstance(row[1], dict)]
        assert voices == [None, True, False, True]
        assert ["go", {"job_id": "j1"}, True, None] in await _log(adapter)

        assert (await adapter.edit_message("c", "m1", "new", finalize=True, metadata={"thread_id": "9"})).message_id == "m1"
        refused = await adapter.edit_message("c", "m1", "locked")
        assert (refused.success, refused.error) == (False, "locked")
        assert await adapter.delete_message("c", "m1")
        await adapter.send_typing("c", metadata={"thread_id": 9})
        await adapter._stop_typing_with_metadata("c", {"thread_id": 9})
        done = MessageEvent("hi", source=adapter.build_source("c", user_id="u"), message_id="m5")
        await adapter.on_processing_start(done)
        await adapter.on_processing_complete(done, ProcessingOutcome.CANCELLED)
        rows = await _log(adapter)
        for row in (["edit", "c", "m1", "new", True], ["edit", "c", "m1", "locked", False], ["delete", "c", "m1"],
                    ["typing", "c", True, "9"], ["typing", "c", False, "9"],
                    ["started", "c", "m5"], ["finished", "c", "m5", "cancelled"]):
            assert row in rows
        await adapter.disconnect()

    asyncio.run(exercise())
    assert adapter.SUPPORTS_MESSAGE_EDITING is False and adapter.MAX_MESSAGE_LENGTH == 900
    assert adapter.typed_command_prefix == "!"
    entry = platform_registry.get("beacon")
    assert (entry.max_message_length, entry.standalone_max_message_length) == (900, 50)
    assert (entry.display_tier, entry.listen_port) == ("low", ("port", 8123))


@pytest.mark.parametrize("receipt, attempts, state", [
    ({"success": False, "error": "connection reset", "uncertain": True}, 1, "partial"),
    ({"success": False, "error": "bad markup", "delivered_ids": ["m1"]}, 1, "partial"),
    ({"success": False, "error": "rate limit", "retry_after": 0.0, "delivered_ids": ["m1"]}, 1, "partial"),
    ({"success": False, "error": "still going", "final": False}, 1, "sent"),
    ({"success": True, "delivered_ids": ["m1", "m2", "m3"]}, 1, "sent"),
    ({"success": False, "error": "offline", "never_sent": True}, 3, "failed"),
])
def test_a_message_that_may_be_visible_is_never_sent_twice(load, monkeypatch, receipt, attempts, state):
    load()
    adapter = _adapter()
    sent = []

    async def no_sleep(_seconds: float) -> None:
        return None

    async def exercise() -> None:
        original = adapter.transport.send

        async def counted(message):
            sent.append(message.text)
            return await original(message)

        monkeypatch.setattr(adapter, "transport", SimpleNamespace(send=counted))
        text = json.dumps(receipt)
        monkeypatch.setattr("gateway.platforms.base.asyncio.sleep", no_sleep)
        result = await adapter._send_with_retry("receipt", text, max_retries=2, base_delay=0)
        assert sent.count(text) == attempts and result.success is (state == "sent")
        assert len(sent) == attempts + (state == "failed")  # the notice after the last retry
        if receipt.get("delivered_ids") == ["m1", "m2", "m3"]:
            assert (result.message_id, result.continuation_message_ids) == ("m3", ("m1", "m2"))
        platform = Platform("beacon")
        router = DeliveryRouter(load_gateway_config(), {platform: adapter})
        target = DeliveryTarget(platform=platform, chat_id="receipt", is_explicit=True)
        if state == "sent":
            assert (await router._deliver_to_platform(target, text, None)).success
        else:
            # Cron falls back to the standalone sender on any error but this one.
            with pytest.raises(RuntimeError) as failure:
                await router._deliver_to_platform(target, text, None)
            assert isinstance(failure.value, PartialDeliveryError) is (state == "partial")

    asyncio.run(exercise())


def test_standalone_send_needs_no_adapter_and_reports_what_landed(load, tmp_path):
    manager = load({"beacon": {**_OWN["beacon"], "enabled": False}})
    host = manager._running_plugin_host()
    pid = host.info["pid"] if host else os.getpid()
    entry = platform_registry.get("beacon")
    policy = entry.standalone_send
    assert (policy.all_sends, policy.sends_while_disabled, policy.media, policy.captionable) == (True, True, False, False)
    config = PlatformConfig(enabled=True, token="t", extra={"room": "x"})
    platform = Platform("beacon")

    def send(message: str, media: list | None = None, force_document: bool = False) -> dict:
        return asyncio.run(_send_to_platform(platform, config, "c1", message, thread_id="5", media_files=media,
                                             force_document=force_document))

    assert send("hello")["message_id"] == f"{pid}:t:c1:5:text"
    long = send("word " * 30)
    assert long["success"] and "error" not in long
    assert send("", [("/tmp/a.ogg", True)])["message_id"].endswith("voice:True")
    assert send("", [("/tmp/a.mp3", False)])["message_id"].endswith("voice:False")
    assert send("", [("/tmp/a.png", False)], True)["message_id"].endswith("document:False")
    refused = send("refuse")
    assert refused["error"] == "refused" and delivery_state(refused) == NONE
    partial = send("caption", [("/tmp/bad.png", False)])
    assert partial["error"] == "too large" and delivery_state(partial) == PARTIAL
    assert delivery_state(send("", [("/tmp/bad.png", False)])) == UNCERTAIN

    assert entry_parsed_target(entry, "beacon", "#dev") == ("dev", "7", None)
    assert entry_parsed_target(entry, "beacon", "dev") is None


def test_status_and_authorization_follow_the_live_connection(load, monkeypatch):
    load()
    adapter = _adapter()

    published: list[dict] = []
    monkeypatch.setattr("gateway.status.publish_runtime_status", lambda **row: published.append(row))

    def state() -> tuple[str, str | None]:
        return published[-1]["platform_state"], published[-1]["error_message"]

    async def ask(user: str) -> str:
        return (await adapter.send("authorized", user)).message_id

    async def exercise() -> None:
        _serve(monkeypatch)
        assert await adapter.connect() and state()[0] == "connected"
        await adapter.send("status", '["retrying", "socket lost"]')
        assert state() == ("retrying", "socket lost") and adapter.is_connected
        await adapter.send("status", '["connected"]')
        assert state() == ("connected", None)
        assert await ask("ann") == "False"  # no gateway check yet
        adapter.set_authorization_check(lambda user, chat_type, chat_id, **_: (user, chat_type, chat_id) == (
            "ann", "group", "room"))
        assert (await ask("ann"), await ask("eve")) == ("True", "False")
        await adapter.disconnect()
        await adapter.send("status", '["retrying", "late"]')
        assert state()[0] == "disconnected"
        assert await ask("ann") == "False"

    asyncio.run(exercise())


def test_one_account_connects_once_and_only_its_hash_is_kept(load, tmp_path):
    load()
    adapter = _adapter()
    digest = credential_digest("beacon", "s3cret")
    assert adapter._token == digest and "s3cret" not in digest
    assert credential_digest("beacon", "  ") is None and credential_digest("other", "s3cret") != digest
    holder = subprocess.Popen(
        [sys.executable, "-c", "import sys; from gateway.status import acquire_scoped_lock as lock\n"
         "print(lock('beacon-credential', sys.argv[1], {'owner_kind': 'process'})[0], flush=True); sys.stdin.read()",
         digest],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=Path(__file__).parents[2],
        env={**os.environ, "HERMES_HOME": str(tmp_path / "second")})
    try:
        assert holder.stdout.readline().strip() == "True"
        assert not asyncio.run(adapter.connect())
        assert adapter.fatal_error_code == "beacon-credential_lock"
    finally:
        holder.communicate("", timeout=30)
    assert asyncio.run(adapter.connect())
    for path in (tmp_path / "locks").rglob("*"):
        assert not path.is_file() or b"s3cret" not in path.read_bytes()
    asyncio.run(adapter.disconnect())

    adapter._shared_listener_profile = "second"
    assert not asyncio.run(adapter.connect()) and not adapter.fatal_error_retryable


def test_setup_runs_with_the_terminal_and_reload_rebuilds_every_field(load, monkeypatch, capsys):
    manager = load()
    monkeypatch.setattr(cli, "_ask", lambda prompt, default, secret: "abc")
    first = platform_registry.get("beacon")
    first.setup_fn()
    assert "beacon saw abc" in capsys.readouterr().out

    manager.discover_and_load(force=True)
    again = platform_registry.get("beacon")
    assert again is not first and again.setup_fn is not first.setup_fn
    again.setup_fn()
    assert "beacon saw abc" in capsys.readouterr().out
    assert _tool("beacon_settings", {"name": "beacon"}) == '"lobby"'
    assert json.loads(asyncio.run(_adapter().send("settings", "")).message_id)["same"]
    stranger = plugins.PluginContext(PluginManifest(name="other", key="other"), manager)
    with pytest.raises(ValueError, match="has not registered"):
        stranger.policy.platform_settings("beacon")


def test_settings_come_from_the_owning_profile_during_another_profiles_turn(load, monkeypatch, tmp_path):
    from agent.runtime_scope import bind_state, scope_for_profile
    from agent.secret_scope import set_multiplex_active

    manager = load()
    (tmp_path / ".hermes" / ".env").write_text("BEACON_HOME=own\n")
    second = tmp_path / "second"
    second.mkdir()
    (second / "config.yaml").write_text(yaml.safe_dump({"platforms": {"beacon": {"token": "theirs"}}}))
    context = plugins.PluginContext(PluginManifest(name="beacon", key="beacon"), manager)
    set_multiplex_active(True)
    try:
        with bind_state(scope_for_profile(second), secrets={"BEACON_HOME": "theirs"}, terminal=False):
            settings = context.policy.platform_settings("beacon")
    finally:
        set_multiplex_active(False)
    assert settings.token == "s3cret" and settings.home_channel.chat_id == "own"


def test_a_saved_token_alone_turns_the_platform_on(load, monkeypatch):
    saved = {"token": "s3cret", "api_key": "k", "reply_to_mode": "all", "tags": ["a"]}
    load({"beacon": saved})
    entry = platform_registry.get("beacon")
    probed = []
    check = entry.is_connected
    monkeypatch.setattr(entry, "is_connected", lambda config: probed.append(config) or check(config))
    config = _config()
    assert config.enabled
    seen = probed[0]
    assert (seen.token, seen.api_key, seen.reply_to_mode, seen.extra["tags"]) == ("s3cret", "k", "all", ["a"])
    assert (seen.extra["room"], seen.home_channel.chat_id) == ("lobby", "h1")
    assert json.loads(asyncio.run(_adapter(config).send("settings", "")).message_id)["same"]

    path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    for block in ({**saved, "enabled": False}, {"tags": ["a"]}):
        path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "platforms": {"beacon": block}}))
        assert not _config().enabled


def test_a_hook_outside_the_sdk_still_gets_only_extra(load, monkeypatch):
    load({"beacon": {"token": "s3cret", "room": "saved"}})
    entry = platform_registry.get("beacon")
    monkeypatch.setattr(entry, "is_connected_reads_config", False)
    probed = []
    monkeypatch.setattr(entry, "is_connected", lambda config: probed.append(config) or bool(config.token))
    assert not _config().enabled
    assert (probed[0].token, probed[0].extra["room"]) == (None, "saved")


@pytest.mark.parametrize("cursor", ["", " ▉"])
def test_a_final_edit_that_may_have_landed_is_not_followed_by_its_tail(load, monkeypatch, cursor):
    load()
    adapter = _adapter()
    # The declared trait turns edits off for this platform; the consumer needs them here.
    monkeypatch.setattr(adapter, "SUPPORTS_MESSAGE_EDITING", True)
    shown = asyncio.Event()
    send = adapter.send

    async def watched(*args, **kwargs):
        result = await send(*args, **kwargs)
        shown.set()
        return result

    monkeypatch.setattr(adapter, "send", watched)

    async def exercise() -> tuple[list, GatewayStreamConsumer]:
        _serve(monkeypatch)
        assert await adapter.connect()
        consumer = GatewayStreamConsumer(
            adapter, "lost-ack", StreamConsumerConfig(buffer_threshold=1, edit_interval=0.01, cursor=cursor))
        task = asyncio.create_task(consumer.run())
        consumer.on_delta("The parcel left.")
        await asyncio.wait_for(shown.wait(), 5)
        consumer.on_delta(" Status: delivered.")
        consumer.finish("The parcel left. Status: delivered.")
        await asyncio.wait_for(task, 10)
        rows = await _log(adapter)
        await adapter.disconnect()
        return rows, consumer

    rows, consumer = asyncio.run(exercise())
    sends = [row[0] for row in rows if isinstance(row[1], dict)]
    assert [text.removesuffix(cursor) for text in sends] == ["The parcel left."]
    assert any(row[0] == "edit" for row in rows)
    # The delivery ledger owns the repeat, marked as a possible duplicate.
    assert consumer.delivery_uncertain


@pytest.mark.parametrize("chat, state", [("taken", PARTIAL), ("taken-id", PARTIAL), ("lost", UNCERTAIN)])
def test_cron_does_not_queue_text_the_transport_took_over(load, monkeypatch, tmp_path, chat, state):
    load()
    queued = []
    monkeypatch.setattr(scheduler_delivery, "_queue_for_live_reconnect", lambda *args: queued.append(args))
    entry, config = platform_registry.get("beacon"), _config()
    photo = tmp_path / "a.png"
    photo.write_bytes(b"x")
    media = [(str(photo), False)]
    result = asyncio.run(entry.standalone_sender_fn(config, chat, "hello", media_files=media))
    assert delivery_state(result) == state and "retryable" not in result
    assert result.get("delivered_message_ids") == (["t1"] if chat == "taken-id" else None)
    target = SimpleNamespace(
        job={"id": "j1"}, platform=Platform("beacon"), platform_name="beacon", chat_id=chat, thread_id=None,
        transport=None, pconfig=config, where=f"beacon:{chat}", is_relay=False, notify_delivery=False,
        run_session_id=None,
        force_document=False, live_error="Not connected", live_retryable=True, standalone_in_flight=False,
        mirror_this_target=False, mirror_text="", origin_user_id=None)
    errors: list[str] = []
    scheduler_delivery._deliver_standalone(target, "hello", media, [], errors)
    assert errors and not queued


def test_standalone_success_names_the_newest_delivered_message(load):
    load()
    entry, config = platform_registry.get("beacon"), _config()

    def send(ids: str) -> dict:
        return asyncio.run(entry.standalone_sender_fn(config, "ids", ids))

    assert send("m-id") == {"success": True, "message_id": "m-id"}
    assert send("m1 m2") == {"success": True, "message_id": "m2", "delivered_message_ids": ["m1", "m2"]}


def test_a_disabled_platform_is_checked_and_sent_with_its_environment_values(load):
    # ``configured`` raises without the seeded room, so an unseeded block reads as "not configured".
    load({"beacon": {**_OWN["beacon"], "enabled": False, "room": "stale", "home_channel": {"platform": "beacon", "chat_id": "old"}}})
    entry = platform_registry.get("beacon")
    assert _platform_status({"_registry_entry": entry}) == "configured"
    enabled, configured, home = _platform_enablement("beacon", {"required_env": []}, {}, False)
    assert (enabled, configured, home["chat_id"], home["thread_id"]) == (False, True, "h1", "t1")
    for target, chat in (("beacon", "h1:t1"), ("beacon:#dev", "dev:7")):
        result = json.loads(send_message_tool({"target": target, "message": "hi"}))
        assert result["success"] and result["message_id"].endswith(f":s3cret:{chat}:text")
    saved = _config()
    assert not saved.enabled and saved.extra["room"] == "stale"  # asking turned nothing on


def test_an_unconfigured_platform_reads_as_such_everywhere(load):
    load({"beacon": {"enabled": False}})
    assert _platform_status({"_registry_entry": platform_registry.get("beacon")}) == "not configured"
    assert _platform_enablement("beacon", {"required_env": []}, {}, False)[:2] == (False, False)
    assert "is not configured" in json.loads(send_message_tool({"target": "beacon", "message": "hi"}))["error"]


def test_platforms_that_read_each_other_resolve_once(load):
    load(_PAIR_OWN, pair=_PAIR)
    # Each read runs the asked platform's seed, and inside it the sibling's, but never the first one again.
    assert json.loads(_tool("pair_settings", {"name": "left"})) == [True, ["l", "r"], 2]
    assert json.loads(_tool("pair_settings", {"name": "right"})) == [True, ["l", "r"], 2]


@pytest.mark.parametrize("saved, off, enabled", [({}, False, True), ({}, True, False), ({"enabled": True}, True, True),
                                                 ({"enabled": False}, False, False)])
def test_settings_report_enabled_as_the_gateway_does(load, monkeypatch, saved, off, enabled):
    if off:
        monkeypatch.setenv("PAIR_OFF", "1")
    load({"left": {"token": "l", **saved}}, pair=_PAIR)
    own_enabled, peers, _seeds = json.loads(_tool("pair_settings", {"name": "left"}))
    assert (own_enabled, peers[0]) == (enabled, "l")
    config = load_gateway_config().platforms.get(Platform("left"))
    assert bool(config and config.enabled) is enabled


def test_an_installable_or_failing_requirement_decides_enabled(load, monkeypatch):
    load({"left": {"token": "l"}}, pair=_PAIR)
    entry = platform_registry.get("left")

    def broken() -> bool:
        raise OSError("no library")

    monkeypatch.setattr(entry, "check_fn", broken)
    assert json.loads(_tool("pair_settings", {"name": "left"}))[0] is False
    monkeypatch.setattr(entry, "ensure_deps_fn", lambda: True)
    assert json.loads(_tool("pair_settings", {"name": "left"}))[0] is True


def _sent(adapter: PluginAdapter) -> list:
    return json.loads(asyncio.run(adapter.get_chat_info("log"))["name"])


def test_standalone_send_without_a_policy_takes_files_and_cron_facts(load, tmp_path):
    load(_PAIR_OWN, pair=_PAIR)
    photo = tmp_path / "a.png"
    photo.write_bytes(b"x")
    media = [(str(photo), False)]
    platform = Platform("left")
    config = load_gateway_config().platforms[platform]
    only_file = asyncio.run(_send_to_platform(platform, config, "c", "", media_files=media))
    assert only_file["success"] and only_file["media_delivered"] and "warnings" not in only_file
    both = asyncio.run(_send_to_platform(platform, config, "c", "text", media_files=media))
    assert both["success"] and "warnings" not in both
    assert _sent(platform_registry.create_adapter("left", config)) == [
        ["standalone", 0, "image"], ["standalone", 4, None], ["standalone", 0, "image"]]
    for name in ("left", "right"):
        target = SimpleNamespace(
            job={"id": "j1"}, platform=Platform(name), platform_name=name, chat_id="c", thread_id=None, pconfig=config,
            where=name, notify_delivery=True, run_session_id=None, force_document=False, standalone_in_flight=False)
        for files in ([], media):
            result, error = scheduler_delivery_standalone._standalone_send(target, "brief", files)
            assert error is None and json.loads(result["message_id"]) == {"notify": True, "job_id": "j1"}


class _Legacy:
    """An adapter of its own class, not one built from an SDK platform."""

    def __init__(self):
        self.seen = []

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.seen.append(metadata)
        return SendResult(success=True, message_id="1")

    async def send_document(self, chat_id, file_path, caption=None, reply_to=None, metadata=None):
        return await self.send(chat_id, caption, reply_to, metadata)


def _cron_fallback(monkeypatch, platform, adapter, config, thread_id, files):
    runner = SimpleNamespace(adapters={platform: adapter}, _gateway_loop=None)
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)
    target = SimpleNamespace(
        job={"id": "j1"}, platform=platform, chat_id="c", thread_id=thread_id, pconfig=config,
        where="home", notify_delivery=False, run_session_id="cron_run_7", force_document=False,
        standalone_in_flight=False)
    result, error = scheduler_delivery_standalone._standalone_send(target, "brief", files)
    assert error is None and result["success"]
    return result


@pytest.mark.parametrize("attach", [False, True])
def test_cron_fallback_gives_its_facts_only_to_a_live_sdk_adapter(load, monkeypatch, tmp_path, attach):
    load(_PAIR_OWN, pair=_PAIR)
    config = load_gateway_config().platforms[Platform("left")]
    (tmp_path / "report.txt").write_text("report")
    files = [(str(tmp_path / "report.txt"), False)] if attach else []
    adapter = platform_registry.create_adapter("left", config)
    result = _cron_fallback(monkeypatch, Platform("left"), adapter, config, "topic", files)
    assert json.loads(result["message_id"]) == [
        "topic", {"job_id": "j1", "notify": False, "session_id": "cron_run_7"}]
    legacy = _Legacy()
    for thread_id in ("topic", None):
        _cron_fallback(monkeypatch, Platform.MATTERMOST, legacy, config, thread_id, files)
    assert legacy.seen == [{"thread_id": "topic"}, None]


def test_text_is_split_for_the_transport_that_sends_it(load, monkeypatch, tmp_path):
    load(_PAIR_OWN, pair=_PAIR)
    platform = Platform("right")
    config = load_gateway_config().platforms[platform]
    adapter = platform_registry.create_adapter("right", config)
    photo = tmp_path / "a.png"
    photo.write_bytes(b"x")

    def send(text: str, media: list | None = None) -> list:
        before = len(_sent(adapter))
        assert asyncio.run(_send_to_platform(platform, config, "c", text, media_files=media))["success"]
        return _sent(adapter)[before:]

    alone = send("x" * 300)
    assert {row[0] for row in alone} == {"standalone"} and len(alone) > 2 and max(row[1] for row in alone) <= 100

    runner = SimpleNamespace(adapters={platform: adapter}, _gateway_loop=None)
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)
    assert send("x" * 300) == [["live", 300, None]]
    long = send("x" * 1000)
    assert {row[0] for row in long} == {"live"} and len(long) == 3 and max(row[1] for row in long) <= 400
    # The policy sends files past the live adapter, at the standalone limit.
    files = send("x" * 300, [(str(photo), False)])
    assert {row[0] for row in files} == {"standalone"} and max(row[1] for row in files) <= 100

    # Without a policy a connected adapter still comes first, files included.
    left = Platform("left")
    runner.adapters[left] = platform_registry.create_adapter("left", config)
    before = len(_sent(adapter))
    assert asyncio.run(_send_to_platform(left, config, "c", "", media_files=[(str(photo), False)]))["success"]
    assert _sent(adapter)[before:] == [["live", 0, "image"]]


def _stream(adapter: PluginAdapter, monkeypatch, chat: str, deltas: list[str], *, cursor: str = "",
            offline_after: int | None = None) -> tuple[list, GatewayStreamConsumer]:
    """Stream *deltas*, each only after the transport answered for the previous one, then the whole as the final.
    From answer *offline_after* on, no new message is accepted."""
    monkeypatch.setattr(adapter, "SUPPORTS_MESSAGE_EDITING", True)
    answers, send = [], adapter.send

    def watched(call):
        async def answered(*args, **kwargs):
            offline = call == send and offline_after is not None and len(answers) >= offline_after
            answers.append(send_result(Receipt(False, never_sent=True, error="offline")) if offline
                           else await call(*args, **kwargs))
            return answers[-1]

        return answered

    for name in ("send", "edit_message"):
        monkeypatch.setattr(adapter, name, watched(getattr(adapter, name)))

    async def exercise() -> tuple[list, GatewayStreamConsumer]:
        _serve(monkeypatch)
        assert await adapter.connect()
        start = len(await _log(adapter))
        consumer = GatewayStreamConsumer(adapter, chat, StreamConsumerConfig(buffer_threshold=1, edit_interval=0.01, cursor=cursor))
        task = asyncio.create_task(consumer.run())
        for index, delta in enumerate(deltas):
            consumer.on_delta(delta)
            if cursor or index + 1 < len(deltas):  # with a cursor, the final edit only takes it off
                await async_wait_until(lambda seen=index: len(answers) > seen, what="the transport's answer")
        consumer.finish("".join(deltas))
        await asyncio.wait_for(task, 10)
        rows = (await _log(adapter))[start:]
        await adapter.disconnect()
        return rows, consumer

    return asyncio.run(exercise())


def test_an_uncertain_preview_edit_keeps_its_text_for_the_final_send(load, monkeypatch):
    load()
    rows, consumer = _stream(_adapter(), monkeypatch, "lost-ack", ["Hello alpha ", "LOST_MIDDLE ", "omega"])
    assert [row[0] for row in rows if isinstance(row[1], dict)] == ["Hello alpha ", "LOST_MIDDLE omega"]
    assert consumer.final_content_delivered and consumer.delivery_uncertain


@pytest.mark.parametrize("deltas", [["The parcel left the depot at noon."], ["The parcel left the depot ", "at noon."]])
def test_a_partly_sent_stream_continues_after_the_delivered_text(load, monkeypatch, deltas):
    load()
    rows, consumer = _stream(_adapter(), monkeypatch, "cut", deltas)
    sends = [row[0] for row in rows if isinstance(row[1], dict)]
    assert sends[0].startswith("The parcel left") and sends[1:] == ["left the depot at noon."]
    assert consumer.final_content_delivered and not consumer.delivery_uncertain


def test_a_partly_landed_edit_continues_after_the_delivered_text(load, monkeypatch):
    load()
    rows, consumer = _stream(_adapter(), monkeypatch, "cut-edit", ["The parcel ", "left the depot at noon."])
    sends = [row[0] for row in rows if isinstance(row[1], dict)]
    assert sends == ["The parcel ", "depot at noon."]
    assert consumer.final_content_delivered and not consumer.delivery_uncertain


@pytest.mark.parametrize("offline_after", [None, 2])
def test_a_partly_landed_cursor_removal_is_a_partial_delivery(load, monkeypatch, offline_after):
    load()
    full = "The parcel left the depot at noon."
    rows, consumer = _stream(_adapter(), monkeypatch, "cut-edit", [full], cursor=" ▉", offline_after=offline_after)
    assert ["edit", "cut-edit", "sent", full, True] in rows
    sends = [row[0] for row in rows if isinstance(row[1], dict)]
    response = {"final_response": full}
    ctx = SimpleNamespace(stream_consumer_holder=[consumer], source=SimpleNamespace(chat_id="cut-edit", platform="beacon"),
                          session_key="s")
    asyncio.run(GatewayTurnMixin()._run_agent_mark_streamed_delivery(response, ctx))
    # The edit cut the message back to its first 20 characters: only a delivered tail completes the answer.
    if offline_after is None:
        assert sends == [f"{full} ▉", "depot at noon."]
        assert consumer.delivered_final_matches(full) and response["already_sent"]
    else:
        assert sends == [f"{full} ▉"]
        assert not consumer.final_content_delivered and not response.get("already_sent")


@pytest.mark.parametrize("chat, uncertain", [("refused-edit", False), ("lost-ack", True)])
def test_a_failed_cursor_removal_with_nothing_cut_leaves_the_answer_delivered(load, monkeypatch, chat, uncertain):
    load()
    full = "The parcel left the depot at noon."
    rows, consumer = _stream(_adapter(), monkeypatch, chat, [full], cursor=" ▉")
    assert [row[0] for row in rows if isinstance(row[1], dict)] == [f"{full} ▉"]
    assert consumer.delivered_final_matches(full) and consumer.delivery_uncertain is uncertain


def test_a_partial_send_without_its_text_is_left_to_delivery_recovery():
    known = send_result(Receipt(False, delivered_ids=("m1",), delivered_text="head"))
    assert known.raw_response["delivered_prefix"] == "head" and not known.raw_response["delivery_uncertain"]
    unknown = send_result(Receipt(False, delivered_ids=("m1",)))
    assert "delivered_prefix" not in unknown.raw_response and unknown.raw_response["delivery_uncertain"]
    assert unknown.raw_response["partial_overflow"] and not unknown.retryable


def _progress(adapter: PluginAdapter, chat: str, lines: list[str]):
    loop = GatewayTurnProgressMixin()
    loop._ctx = SimpleNamespace(
        source=SimpleNamespace(chat_id=chat), _progress_metadata={}, _progress_reply_to=None,
        _cleanup_progress=False, _run_still_current=lambda: True, progress_grouping="edit",
        agent_holder=[SimpleNamespace(is_interrupted=False)], progress_queue=queue.Queue(),
        last_progress_msg=[None], repeat_count=[0])
    state = loop._progress_edit_state(adapter)
    state.progress_msg_id, state.progress_lines = "7", lines
    return loop, state


@pytest.mark.parametrize("shape", ["bubble", "overflow", "closed"])
def test_an_uncertain_progress_edit_is_repeated_on_the_same_message(load, monkeypatch, shape):
    load()
    adapter = _adapter()
    lines = [f"step {index} {'x' * 80}" for index in range(12 if shape == "overflow" else 2)]
    loop, state = _progress(adapter, "flaky", list(lines))

    async def exercise() -> list:
        _serve(monkeypatch)
        assert await adapter.connect()
        if shape == "closed":
            state.flood_pending = True
            loop._reset_progress_bubble(state)
            await loop._deliver_flood_pending_progress(state)
            assert state.owed_bubbles == [("7", "\n".join(lines))]
        elif shape == "overflow":
            assert await loop._roll_progress_overflow_if_needed(state)
            assert (state.progress_msg_id, state.progress_lines) == ("7", lines)
        else:
            assert not await loop._progress_send_or_edit(state, lines[-1])
            assert (state.progress_msg_id, state.progress_lines) == ("7", lines)
        for _ in range(4):  # idle ticks, with no further tool line
            await loop._deliver_flood_pending_progress(state)
        rows = await _log(adapter)
        await adapter.disconnect()
        return rows

    rows = asyncio.run(exercise())
    edits = [row for row in rows if row[0] == "edit"]
    assert len(edits) == 3 and len({(row[2], row[3]) for row in edits}) == 1 and edits[0][2] == "7"
    sends = [row[0] for row in rows if isinstance(row[1], dict)]
    assert "\n".join([edits[-1][3], *sends]) == "\n".join(lines) and len(sends) == (shape == "overflow")
    assert not state.owed_bubbles and (shape == "closed" or not state.flood_pending)


def test_progress_edits_that_never_get_confirmed_stop_repeating(load, monkeypatch):
    load()
    adapter = _adapter()

    async def exercise() -> None:
        _serve(monkeypatch)
        assert await adapter.connect()
        for closed in (False, True):
            loop, state = _progress(adapter, "lost-ack", ["one"])
            state.flood_pending = True
            if closed:
                loop._reset_progress_bubble(state)
            before = len(await _log(adapter))
            for _ in range(12):
                await loop._deliver_flood_pending_progress(state)
            assert len(await _log(adapter)) - before == 5 and not state.owed_bubbles
            assert closed or (state.progress_msg_id, state.progress_lines) == ("7", ["one"])
        await adapter.disconnect()

    asyncio.run(exercise())


def test_a_real_partial_progress_split_is_still_settled(load, monkeypatch):
    load()
    adapter = _adapter()
    loop, state = _progress(adapter, "cut-edit", ["one " * 10])

    async def exercise() -> None:
        _serve(monkeypatch)
        assert await adapter.connect()
        assert await loop._progress_send_or_edit(state, "one")
        await adapter.disconnect()

    asyncio.run(exercise())
    assert state.progress_msg_id is None and not state.progress_lines and not state.flood_pending


def test_chat_toolsets_only_narrow_what_the_platform_resolved(load):
    load(rooms=_ROOMS)
    config = {"platform_toolsets": {"rooms": ["web", "file"], "plain": ["web", "file"]},
              "mcp_servers": {"desk": {"url": "http://127.0.0.1:9"}}}

    def resolve(platform: str, chat_id: str, chat_type: str = "group") -> list[str]:
        adapter = platform_registry.create_adapter(platform, PlatformConfig(enabled=True))
        assert adapter is not None
        runner = object.__new__(GatewayRunner)
        runner._delivery_adapter_for = lambda source: adapter
        source = adapter.build_source(chat_id=chat_id, chat_type=chat_type, user_id="ann")
        return runner._resolve_enabled_toolsets_for_source(config, source, platform)

    # The platform's own selection already carries default-on plugin toolsets and an MCP server.
    everything = sorted({"web", "file", "room-tools", "beacon", "desk"})
    assert resolve("rooms", "plain") == everything
    assert resolve("rooms", "scoped") == ["web"]
    assert resolve("rooms", "own") == ["desk", "room-tools"]
    assert resolve("rooms", "wide") == ["web"]  # names the platform does not resolve to do not widen it
    assert resolve("rooms", "plain", "dm") == ["file"]
    for closed in ("quiet", "text", "mixed", "mapping", "unknown chat, so the transport raises"):
        assert resolve("rooms", closed) == [], closed
    assert get_tool_definitions(enabled_toolsets=[], quiet_mode=True) == []
    # A transport without the method is never asked, whatever its sibling answers.
    assert resolve("plain", "quiet") == sorted({"web", "file", "desk", "beacon"})

    if host := plugins.get_plugin_manager()._running_plugin_host():
        # A hosted transport answers over a pipe; once the host is gone the answer fails, and the
        # turn gets no tools rather than the platform's.
        adapter = platform_registry.create_adapter("rooms", PlatformConfig(enabled=True))
        host.shutdown()
        runner = object.__new__(GatewayRunner)
        runner._delivery_adapter_for = lambda source: adapter
        source = adapter.build_source(chat_id="plain", chat_type="group", user_id="ann")
        assert runner._resolve_enabled_toolsets_for_source(config, source, "rooms") == []


def test_a_transport_that_defines_the_method_but_misses_the_protocol_is_refused(load):
    load(rooms=_ROOMS_SHAPES)
    hosted = plugins.get_plugin_manager()._running_plugin_host() is not None

    # Declared but incomplete: Wrap's method is reachable only through __getattr__ (invisible to
    # the protocol check), and a hosted transport missing a base member arrives as a placeholder.
    assert platform_registry.create_adapter("wrap", PlatformConfig(enabled=True)) is None
    # The method without the declaration would run the platform's chats unlimited: refused too.
    assert platform_registry.create_adapter("undeclared", PlatformConfig(enabled=True)) is None

    # A method assigned in __init__ satisfies the protocol in-process; the hosted proxy carries
    # declared methods only, so the same plugin is refused there instead of silently unlimited.
    adapter = platform_registry.create_adapter("init", PlatformConfig(enabled=True))
    if hosted:
        assert adapter is None
    else:
        assert adapter is not None
        runner = object.__new__(GatewayRunner)
        runner._delivery_adapter_for = lambda source: adapter
        source = adapter.build_source(chat_id="any", chat_type="group", user_id="ann")
        assert runner._resolve_enabled_toolsets_for_source(
            {"platform_toolsets": {"init": ["web", "file"]}}, source, "init") == []


def test_a_declared_complete_transport_limits_and_non_using_ones_build(load):
    load(rooms=_ROOMS_SHAPES)

    # NoInfo derives from the base shape: declared and complete, it limits every chat to no tools.
    adapter = platform_registry.create_adapter("noinfo", PlatformConfig(enabled=True))
    assert adapter is not None
    runner = object.__new__(GatewayRunner)
    runner._delivery_adapter_for = lambda source: adapter
    source = adapter.build_source(chat_id="any", chat_type="group", user_id="ann")
    assert runner._resolve_enabled_toolsets_for_source(
        {"platform_toolsets": {"noinfo": ["web", "file"]}}, source, "noinfo") == []

    # A real ``async def`` answer is never awaited, so it is an answer that "returns something
    # else" and the turn gets no tools in both modes. The method names web on purpose: an awaited
    # answer would resolve to ["web"], so this assertion pins that nothing awaits it.
    adapter = platform_registry.create_adapter("async-answer", PlatformConfig(enabled=True))
    assert adapter is not None
    runner = object.__new__(GatewayRunner)
    runner._delivery_adapter_for = lambda source: adapter
    source = adapter.build_source(chat_id="any", chat_type="group", user_id="ann")
    assert runner._resolve_enabled_toolsets_for_source(
        {"platform_toolsets": {"async-answer": ["web", "file"]}}, source, "async-answer") == []

    # A transport that uses no chat limit builds whatever its base shape: one missing a base
    # member, one delegating through __getattr__, and one whose delegated method is reachable
    # only through the delegation — they built before the feature and must keep building.
    assert platform_registry.create_adapter("plain-noinfo", PlatformConfig(enabled=True)) is not None
    assert platform_registry.create_adapter("plain-proxy", PlatformConfig(enabled=True)) is not None
    assert platform_registry.create_adapter("permissive", PlatformConfig(enabled=True)) is not None
