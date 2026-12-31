"""Registration metadata, access checks and the optional delivery contracts of an SDK platform, through the
gateway's registry and delivery paths. Every test that loads the plugin runs in both isolation modes."""

import asyncio
import contextvars
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import hermes_yaml as yaml
from cron import scheduler_delivery
from agent.delegation_context import delegated_child_context
from agent.secret_scope import set_multiplex_active
from gateway import delivery_ledger, session_context
from gateway.config import GatewayConfig, Platform, PlatformConfig, platform_binds_port
from gateway.outbound.send import _send_live_adapter_media, _send_to_platform
from gateway.outbound.targets import _parse_target_ref, resolve_send_target
from gateway.platform_adapter import AdapterFactory, Inbound, Media, Outbound, PlatformSettings, Receipt
from gateway.platform_registry import platform_registry
from gateway.platforms._shared import NONE, delivery_state, get_scoped_secret
from gateway.platforms.base import BasePlatformAdapter, SendResult, get_audio_cache_dir
from gateway.platforms.plugin import PluginAdapter, send_result
from gateway.platforms.event import MessageEvent
from gateway.platforms.plugin_send import StandaloneSender
from gateway.run import GatewayRunner, _profile_runtime_scope
from gateway.run_turn_final_reconcile import edit_preview_to_final
from gateway.session import SessionSource
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from hermes_cli import plugins
from hermes_cli.gateway_migrate import platform_serves_profile_prefix
from hermes_cli.web_routers.messaging import _env_value_rules, _validate_messaging_env_value
from hermes_constants import get_hermes_home
from hermes_sdk.platform import Platform as Declaration
from hermes_sdk.platform import PlatformDashboard, SendPolicy
from persistence_assembly import profile_scope
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_FERRY = """
import json, os
from hermes_sdk import Plugin
from hermes_sdk.platform import (
    ChatInfo, Platform, PlatformDashboard, PlatformTraits, Receipt, SendPolicy,
)

plugin = Plugin()
log = []


class Ferry:
    def __init__(self, services):
        self.failures = 0

    async def connect(self, dispatch, *, report_failure, is_reconnect, intake_allowed, gateway_topology=None):
        self.intake_allowed = intake_allowed
        self.previous = getattr(self, "topology", None)
        self.topology = gateway_topology
        self.initial = await gateway_topology() if gateway_topology else None
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return ChatInfo(json.dumps(log), "forum")

    async def send(self, message):
        media = message.payload
        row = {"text": message.text, "plain": message.plain_text, "origin": message.origin,
               "session": message.origin_session_id, "delegated": message.delegated}
        if media is not None:
            row["file"] = [os.path.basename(media.source), os.path.exists(media.source)]
        log.append(row)
        if message.chat_id == "topology":
            read = self.previous if message.text == "previous" else self.topology
            value = self.initial if message.text == "initial" else await read()
            fields = None if value is None else [value.primary_profile, value.multiplexed, value.revision]
            return Receipt(True, message_id=json.dumps(fields))
        if message.chat_id == "intake":
            return Receipt(True, message_id=str(await self.intake_allowed(*json.loads(message.text))))
        if message.chat_id == "blocked":
            return Receipt(False, error="rate limit: blocked by the user", retry_after=0.0, permanent=True)
        if message.chat_id == "markup" and not message.plain_text:
            return Receipt(False, error="bad markup")
        if message.chat_id == "split":
            return Receipt(False, error="lost", delivered_ids=("m1",), delivered_text="one ", resume_token="t1")
        return Receipt(True, message_id="sent")

    async def resume(self, chat_id, token, *, reply_to):
        log.append({"resume": token, "reply_to": reply_to})
        if token == "t1":
            return Receipt(False, error="lost again", resume_token="t2")
        return Receipt(True, message_id="m2")

    async def delete(self, chat_id, message_id):
        log.append({"delete": message_id})
        return True


class Editor(Ferry):
    resume = delete = None

    def __init__(self, services):
        pass

    async def edit(self, chat_id, message_id, text, *, final):
        return Receipt(True)


async def deliver(services, message):
    media = message.payload
    if message.text == "raise":
        raise RuntimeError("POST https://api.invalid/?access_token=hunter2secret failed")
    if message.text == "refuse":
        return Receipt(False, error="https://api.invalid/?access_token=hunter2secret", never_sent=True, permanent=True)
    if message.text == "offline":
        return Receipt(False, error="no route", never_sent=True)
    return Receipt(True, message_id=json.dumps([
        "standalone", media and [os.path.basename(media.source), os.path.exists(media.source)],
        message.origin, message.origin_session_id, message.delegated]))


def connected(services, settings):
    if settings.extra.get("broken"):
        raise OSError("no library")
    return bool(settings.token and settings.extra.get("account"))


plugin.platform(Platform(
    name="ferry", label="Ferry", available=lambda: True, create=Ferry,
    access_policy=True, access_policy_case_insensitive=True, access_policy_wildcard=True,
    group_allowed_chats_env="FERRY_CHATS",
    config_connected=connected, binds_port=lambda settings: settings.extra.get("mode") == "webhook",
    target_ref_syntax=lambda ref: (ref[1:], "7") if ref.startswith("#") else None,
    env_enable_credentials=("FERRY_TOKEN",), shared_env_prefixes=("FERRY_",), install_hint="Install ferry-sdk",
    env_value_rules={"FERRY_TOKEN": (lambda value: value.startswith("fy-"), "Must start with fy-")},
    dashboard=PlatformDashboard(label="Ferry card", description="Chat by ferry", docs_url="https://ferry.invalid",
                                env_vars=("FERRY_TOKEN", "FERRY_ROOM")),
    standalone_send=deliver, send_policy=SendPolicy(media=True, text_direct=True),
    traits=PlatformTraits(splits_long_messages=True, opus_voice=True, listen_port=("port", 8123),
                          supports_code_blocks=True, serial_receive_loop=True, serves_profile_prefix=True),
))
plugin.platform(Platform(
    name="editor", label="Editor", available=lambda: True, create=Editor, required_env=("FERRY_ROOM",)))
"""


@pytest.fixture(params=["in_process", "host"])
def load(tmp_path, monkeypatch, request):
    def start(source: str = _FERRY) -> plugins.PluginManager:
        home = _home_with_plugins(tmp_path, monkeypatch, {"ferry": source}, isolation=request.param)
        (home / "plugins" / "ferry" / "plugin.yaml").write_text(yaml.safe_dump({
            "name": "ferry", "version": "1.0", "optional_env": ["FERRY_ROOM"],
            "requires_env": ["FERRY_TOKEN", {"name": "FERRY_ACCOUNT", "description": "Account"}]}))
        manager = plugins.get_plugin_manager()
        manager.discover_and_load(force=True)
        assert (manager._running_plugin_host() is not None) == (request.param == "host")
        return manager

    yield start
    manager = plugins.get_plugin_manager()
    manager.unload()
    if host := manager._running_plugin_host():
        host.shutdown()


@pytest.fixture
def ferry(load, monkeypatch) -> PluginAdapter:
    assert not load().failed_loads()

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("gateway.platforms.base.asyncio.sleep", no_sleep)
    return _adapter()


@pytest.fixture
def transcoded(monkeypatch) -> list[str]:
    """Stand in for ffmpeg; the copies it was asked to write."""
    copies: list[str] = []

    def transcode(path: str, *, output_path: str) -> str | None:
        if "broken" in path:
            return None
        Path(output_path).write_bytes(b"OggS")
        copies.append(output_path)
        return output_path

    monkeypatch.setattr("gateway.platforms.base.transcode_to_ogg_opus", transcode)
    return copies


def _adapter(extra: dict | None = None, name: str = "ferry") -> PluginAdapter:
    adapter = platform_registry.create_adapter(name, PlatformConfig(enabled=True, extra=extra or {}))
    assert isinstance(adapter, PluginAdapter)
    return adapter


async def _log(adapter: PluginAdapter) -> list[dict]:
    return json.loads((await adapter.get_chat_info("log"))["name"])


@pytest.mark.asyncio
async def test_gateway_topology_reader_follows_the_connection(ferry, monkeypatch):
    from hermes_sdk.platform import GatewayTopology

    loop = asyncio.get_running_loop()
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: SimpleNamespace(_gateway_loop=loop))
    current = GatewayTopology("default", False, 0)

    def snapshot():
        assert asyncio.get_running_loop() is loop
        return current

    async def ask(which="current"):
        result = await ferry.send("topology", which)
        assert result.success, result.error
        return json.loads(result.message_id)

    ferry._set_gateway_topology_reader(snapshot)
    assert await ferry.connect()
    assert await ask() == ["default", False, 0]
    current = GatewayTopology("default", True, 3)
    assert await ask("initial") == ["default", False, 0]
    assert await ask() == ["default", True, 3]
    await ferry.disconnect()
    assert await ask() is None
    assert await ferry.connect(is_reconnect=True)
    assert await ask("previous") is None
    assert await ask() == ["default", True, 3]
    await ferry.disconnect()


def test_the_declaration_reaches_setup_dashboard_and_routing(ferry):
    entry = platform_registry.get("ferry")
    assert entry.required_env == []  # the manifest's names may belong to the plugin's tools
    assert platform_registry.get("editor").required_env == ["FERRY_ROOM"]
    assert (entry.dashboard_label, entry.dashboard_description, entry.docs_url, entry.dashboard_env_vars) == (
        "Ferry card", "Chat by ferry", "https://ferry.invalid", ("FERRY_TOKEN", "FERRY_ROOM"))
    assert (entry.install_hint, entry.env_enable_credentials, entry.shared_env_prefixes) == (
        "Install ferry-sdk", ("FERRY_TOKEN",), ("FERRY_",))
    assert entry.standalone_send.media and entry.standalone_send.text_direct and not entry.trusted_inbound

    rules = _env_value_rules("ferry")
    _validate_messaging_env_value(rules, "FERRY_TOKEN", "fy-1")
    with pytest.raises(Exception, match="Must start with fy-"):
        _validate_messaging_env_value(rules, "FERRY_TOKEN", "xoxb-1")

    assert platform_binds_port("ferry", {"mode": "webhook"}) and not platform_binds_port("ferry", {"mode": "socket"})
    assert platform_serves_profile_prefix("ferry") and not platform_serves_profile_prefix("editor")
    assert ferry.supports_code_blocks and ferry.serial_receive_loop
    assert asyncio.run(ferry.get_chat_info("log"))["type"] == "forum"


def test_config_connected_decides_even_with_a_saved_token(ferry):
    platform = Platform("ferry")

    def connected(**fields) -> bool:
        return platform in GatewayConfig(platforms={platform: PlatformConfig(enabled=True, **fields)}
                                         ).get_connected_platforms()

    assert connected(token="t", extra={"account": "a"})
    assert not connected(token="t") and not connected(token="t", extra={"account": "a", "broken": True})


def test_target_syntax_is_a_hint_and_not_the_last_word(ferry):
    assert _parse_target_ref("ferry", "#dev") == ("dev", "7", True)
    assert resolve_send_target("ferry", "12345") == ("12345", None, None)
    assert resolve_send_target("ferry", "user:ann", pass_unresolved_references=True) == ("user:ann", None, None)


@pytest.mark.parametrize("required", ["(\"OTHER_KEY\",)", "(\"lower\",)"])
def test_a_required_name_missing_from_the_manifest_fails_the_load(load, required):
    manager = load(_FERRY.replace('required_env=("FERRY_ROOM",)', f"required_env={required}"))
    (failure,) = manager.failed_loads()
    assert "OTHER_KEY" in failure.error or "environment variables" in failure.error
    assert platform_registry.get("editor") is None


def test_intake_asks_the_policy_that_dispatch_applies(ferry, monkeypatch):
    monkeypatch.setenv("FERRY_CHATS", "Guild-A")
    adapter = _adapter({"group_policy": "allowlist", "dm_policy": "allowlist", "allow_from": ["Ann"]})
    routed = []

    async def handle(event) -> None:
        routed.append(event.source.chat_id)

    monkeypatch.setattr(adapter, "handle_message", handle)

    async def ask(*question: str) -> bool:
        return (await adapter.send("intake", json.dumps(question))).message_id == "True"

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: SimpleNamespace(_gateway_loop=loop))
        assert await adapter.connect()
        assert await ask("ANN") and not await ask("eve")
        assert await ask("eve", "group", "guild-a") and not await ask("eve", "forum", "guild-b")
        for chat, guild in (("c1", "GUILD-A"), ("c2", "guild-b"), ("guild-a", None)):
            await adapter.receive(Inbound(chat, "eve", "hi", chat_type="forum", acl_chat_id=guild))
        assert routed == ["c1", "guild-a"]
        await adapter.disconnect()
        assert not await ask("ANN")

    asyncio.run(exercise())
    assert _adapter({"dm_policy": "allowlist", "allow_from": ["*"]})._is_dm_intake_allowed("eve")
    paired = _adapter()
    assert paired._admits("eve", "dm", "") and not paired._admits("", "dm", "")


def test_callbacks_from_a_foreign_context_read_the_owning_profile(ferry, tmp_path, monkeypatch):
    """A client library calls back on its own thread: nothing is bound there, or another profile is."""
    monkeypatch.setenv("FERRY_CHATS", "launch-chat")
    work = tmp_path / "work"
    work.mkdir()
    (work / ".env").write_text("FERRY_CHATS=work-chat\n")
    routed = []

    def connecting() -> PluginAdapter:
        adapter = _adapter({"group_policy": "allowlist"})

        async def handle(event) -> None:
            routed.append((event.source.chat_id, get_hermes_home() == work, get_scoped_secret("FERRY_CHATS")))

        monkeypatch.setattr(adapter, "handle_message", handle)
        return adapter

    async def admitted(adapter: PluginAdapter) -> list[str]:
        dispatch = adapter._callbacks[0]
        for chat in ("launch-chat", "work-chat"):
            await dispatch(Inbound(chat, "eve", "hi", chat_type="group"))
        return [chat for chat in ("launch-chat", "work-chat") if (await adapter.send(
            "intake", json.dumps(["eve", "group", chat]))).message_id == "True"]

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: SimpleNamespace(_gateway_loop=loop))
        secondary, launch = connecting(), connecting()
        assert await launch.connect()
        with _profile_runtime_scope(work, hydrate_secrets=False):
            assert await secondary.connect()
            assert await admitted(secondary) == ["work-chat"]
            assert await admitted(launch) == ["launch-chat"]
        assert await admitted(secondary) == ["work-chat"]
        assert await admitted(launch) == ["launch-chat"]

    set_multiplex_active(True)
    try:
        asyncio.run(exercise())
    finally:
        set_multiplex_active(False)
    owned, launched = ("work-chat", True, "work-chat"), ("launch-chat", False, "launch-chat")
    assert routed == [owned, launched, owned, launched]


def test_authorized_asks_as_the_profile_that_owns_the_connection(ferry, tmp_path, monkeypatch):
    monkeypatch.setenv("FERRY_USERS", "launch-user")
    work = tmp_path / "work"
    work.mkdir()
    (work / ".env").write_text("FERRY_USERS=work-user\n")

    def connecting() -> PluginAdapter:
        adapter = _adapter()
        adapter.set_authorization_check(lambda user, *_args, **_facts: user == get_scoped_secret("FERRY_USERS"))
        return adapter

    async def allowed(adapter: PluginAdapter) -> list[str]:
        assert adapter._callbacks is not None
        authorized = adapter._callbacks[3]
        return [user for user in ("launch-user", "work-user") if await authorized(user)]

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: SimpleNamespace(_gateway_loop=loop))
        secondary, launch = connecting(), connecting()
        assert await launch.connect()
        with _profile_runtime_scope(work, hydrate_secrets=False):
            assert await secondary.connect()
            assert (await allowed(launch), await allowed(secondary)) == (["launch-user"], ["work-user"])
        assert (await allowed(launch), await allowed(secondary)) == (["launch-user"], ["work-user"])
        await launch.disconnect()
        assert await allowed(launch) == []

    set_multiplex_active(True)
    try:
        asyncio.run(exercise())
    finally:
        set_multiplex_active(False)


def test_a_permanent_refusal_is_sent_once(ferry):
    async def exercise() -> None:
        result = await ferry._send_with_retry("blocked", "hello", max_retries=2, base_delay=0)
        assert not result.success and not result.retryable and result.retry_after is None
        assert len(await _log(ferry)) == 1
        # The streaming fallback waits out a rate limit once; this only reads like one.
        consumer = GatewayStreamConsumer(ferry, "blocked", StreamConsumerConfig())
        await consumer._send_with_flood_retry(content="again", retry_log="%s")
        assert [row["text"] for row in await _log(ferry)] == ["hello", "again"]

    asyncio.run(exercise())


def test_the_plain_text_repeat_is_marked_and_whole(ferry):
    text = "word " * 1000

    async def exercise() -> None:
        assert (await ferry._send_with_retry("markup", text, max_retries=0)).success
        first, second = await _log(ferry)
        assert (first["plain"], second["plain"]) == (False, True) and text.strip() in second["text"]
        ferry.splits_long_messages = False
        await ferry._send_plain_fallback("c", text, reply_to=None, metadata=None)
        assert text[:3500].strip() in (row := (await _log(ferry))[-1])["text"] and len(row["text"]) < 4000

    asyncio.run(exercise())


def test_a_partial_send_resumes_with_the_plugins_token(ferry):
    async def exercise() -> None:
        result = await ferry._send_with_retry("split", "one two", reply_to="r1", max_retries=3, base_delay=0)
        assert result.success and result.message_id == "m2" and result.continuation_message_ids == ("m1",)
        rows = await _log(ferry)
        assert [row.get("text") or row["resume"] for row in rows] == ["one two", "t1", "t2"]
        assert rows[1]["reply_to"] == "r1"
        # Out of attempts: still a partial failure that names what the chat shows.
        failed = await ferry._send_with_retry("split", "one two", max_retries=1, base_delay=0)
        assert not failed.success and ferry._is_partial_delivery(failed)
        assert failed.raw_response["delivered_message_ids"] == ["m1"]
        assert failed.raw_response["delivered_prefix"] == "one "

    asyncio.run(exercise())


class _Scripted:
    """A transport that answers ``send`` and each ``resume`` from a list, raising what is an exception."""

    def __init__(self, *replies: Any) -> None:
        self.replies, self.calls = list(replies), list[str]()

    def _reply(self, call: str) -> Receipt | None:
        self.calls.append(call)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def connect(self, dispatch, *, report_failure, is_reconnect):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        raise NotImplementedError

    async def send(self, message):
        return self._reply(message.text)

    async def resume(self, chat_id, token, *, reply_to):
        return self._reply(token)


@pytest.fixture
def no_jitter(monkeypatch):
    monkeypatch.setattr("gateway.platforms.base.random.uniform", lambda low, high: 0.0)


def _scripted(*replies: Any) -> tuple[_Scripted, PluginAdapter]:
    transport = _Scripted(*replies)
    adapter = AdapterFactory("telegram", lambda config: transport)(PlatformConfig(enabled=True))
    assert isinstance(adapter, PluginAdapter)
    return transport, adapter


@pytest.mark.parametrize("first, second, prefix, ids", [
    ({"delivered_ids": ("m1",), "delivered_text": "one "}, {"delivered_ids": ("m2",), "delivered_text": "two "},
     "one two ", ["m1", "m2"]),
    ({"message_id": "m1", "delivered_text": "one "}, {"message_id": "m2", "delivered_text": "two "},
     "one two ", ["m1", "m2"]),
    ({"message_id": "m1", "delivered_text": "one "}, {}, "one ", ["m1"]),
    # Once a part of unknown text is on screen, nobody can say where to continue.
    ({"delivered_ids": ("m1",)}, {"delivered_ids": ("m2",), "delivered_text": "two "}, None, ["m1", "m2"]),
    ({"delivered_ids": ("m1",), "delivered_text": "one "}, {"delivered_ids": ("m2",)}, None, ["m1", "m2"]),
    ({"message_id": "m1", "delivered_text": "one "}, {"message_id": "m2"}, None, ["m1", "m2"]),
])
def test_every_partial_attempt_adds_to_what_the_chat_shows(no_jitter, first, second, prefix, ids):
    transport, adapter = _scripted(Receipt(False, error="lost", retry_after=0.0, resume_token="t1", **first),
                                   Receipt(False, error="lost", retry_after=0.0, resume_token="t2", **second))
    result = asyncio.run(adapter._send_with_retry("c", "one two three", max_retries=1))
    assert transport.calls == ["one two three", "t1"] and not result.success
    assert result.raw_response["delivered_message_ids"] == ids and result.message_id == ids[-1]
    assert result.raw_response.get("delivered_prefix") == prefix
    assert result.raw_response["delivery_uncertain"] is (prefix is None)


@pytest.fixture
def ledgered(tmp_path, monkeypatch):
    """Send one final reply through the delivery ledger; returns the result, the platforms a redelivery timer was
    armed for and the runner that would redeliver."""
    monkeypatch.setattr(delivery_ledger, "_scope", lambda: profile_scope(home=tmp_path))
    monkeypatch.setattr(delivery_ledger, "ledger_enabled", lambda config=None: True)

    async def send(adapter: PluginAdapter) -> tuple[SendResult, list, GatewayRunner]:
        armed: list = []
        runner = object.__new__(GatewayRunner)
        runner.adapters = {adapter.platform: adapter}
        runner._schedule_flood_redelivery = lambda platform, *, profile=None: armed.append(platform)
        adapter.gateway_runner = runner
        event = MessageEvent(text="q", message_id="q1",
                             source=SessionSource(platform=adapter.platform, chat_id="c", chat_type="dm"))
        result, _ = await adapter.send_final_ledgered(event, "s1", "one two three", {}, reply_to=None)
        return result, armed, runner

    return send


@pytest.mark.parametrize("broken", [ConnectionError("socket lost"), ValueError("bad token"), "not a receipt"])
def test_a_resume_that_breaks_leaves_the_partial_reply_to_the_ledger(no_jitter, ledgered, broken):
    transport, adapter = _scripted(
        Receipt(False, error="lost", retry_after=0.0, delivered_ids=("m1",), delivered_text="one ", resume_token="t1"),
        Receipt(False, error="lost", retry_after=0.0, delivered_ids=("m2",), delivered_text="two ", resume_token="t2"),
        broken)
    result, armed, _runner = asyncio.run(ledgered(adapter))
    assert transport.calls == ["one two three", "t1", "t2"]
    assert not result.success and result.raw_response["delivered_prefix"] == "one two "
    assert result.raw_response["delivered_message_ids"] == ["m1", "m2"]
    assert armed == [adapter.platform]
    assert [row["platform"] for row in delivery_ledger.pending_retries()] == ["telegram"]


def test_a_cancelled_resume_stays_cancelled(no_jitter):
    transport, adapter = _scripted(Receipt(False, delivered_ids=("m1",), resume_token="t1", retry_after=0.0))

    async def cancelled(chat_id, token, *, reply_to):
        raise asyncio.CancelledError

    transport.resume = cancelled
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(adapter._send_with_retry("c", "one two"))


@pytest.mark.parametrize("fields", [
    {}, {"delivered_ids": ("m1",), "delivered_text": "one "}, {"never_sent": True}])
def test_no_ledger_sweep_repeats_a_permanent_refusal(ledgered, monkeypatch, fields):
    """The error text reads like something to retry; only the receipt's own verdict says otherwise."""
    transport, adapter = _scripted(Receipt(False, error="account suspended (rate limit)", permanent=True, **fields))
    result, armed, _runner = asyncio.run(ledgered(adapter))
    assert not result.success and transport.calls == ["one two three"]
    assert armed == [] and delivery_ledger.pending_retries() == []
    later = delivery_ledger.time.time() + 3600
    assert delivery_ledger.sweep_failed_for_runtime("telegram", later) == []
    monkeypatch.setattr(delivery_ledger, "_owner_alive", lambda *_: False)  # the next boot
    assert delivery_ledger.sweep_recoverable(later) == [] and delivery_ledger.pending_resume_sessions() == set()


def test_a_redelivery_refused_for_good_is_the_last_one(ledgered):
    transport, adapter = _scripted(Receipt(False, error="lost", never_sent=True, uncertain=True),
                                   Receipt(False, error="account suspended", permanent=True))

    async def exercise() -> None:
        _result, armed, runner = await ledgered(adapter)
        assert armed == [adapter.platform]
        claimed = delivery_ledger.sweep_failed_for_runtime("telegram", delivery_ledger.time.time() + 3600)
        assert len(claimed) == 1 and await runner._redeliver_claimed_obligations(claimed) == 0
        assert len(transport.calls) == 2 and armed == [adapter.platform]

    asyncio.run(exercise())
    assert delivery_ledger.pending_retries() == []


@pytest.mark.parametrize("permanent", [True, False])
@pytest.mark.parametrize("follow_up_queued", [False, True])
def test_a_streamed_final_refused_for_good_is_not_redelivered(tmp_path, monkeypatch, follow_up_queued, permanent):
    """Parts of it are on screen, but which text is unknown: only a refusal that may pass is sent once more."""
    monkeypatch.setattr(delivery_ledger, "_scope", lambda: profile_scope(home=tmp_path))
    monkeypatch.setattr(delivery_ledger, "ledger_enabled", lambda config=None: True)
    text = "one two three"
    transport, adapter = _scripted(Receipt(False, error="part two rejected", delivered_ids=("m1",), permanent=permanent),
                                   Receipt(True, message_id="again"))
    armed: list = []
    runner: Any = object.__new__(GatewayRunner)
    runner.adapters = {adapter.platform: adapter}
    runner._schedule_flood_redelivery = lambda platform, *, profile=None: armed.append(platform)
    runner._delivery_adapter_for = lambda source: adapter
    runner._voice_realtime_controller_for_event = lambda event: None
    runner._should_send_voice_reply = lambda *args, **kwargs: False
    adapter.gateway_runner = runner
    source = SessionSource(platform=adapter.platform, chat_id="c", chat_type="dm")

    async def exercise() -> None:
        consumer = GatewayStreamConsumer(adapter, "c", StreamConsumerConfig(cursor=""))
        consumer.on_delta(text)
        consumer.finish()
        await asyncio.wait_for(consumer.run(), timeout=10)
        if follow_up_queued:
            assert await runner._deliver_queued_first_response(
                text, source, adapter, text_already_delivered=True, deliver_media=False, stream_consumer=consumer,
                session_key="s1", inbound_message_id="q1")
        else:
            response: dict[str, Any] = {"final_response": text}
            turn: Any = SimpleNamespace(stream_consumer_holder=[consumer], source=source, session_key="s1")
            await runner._run_agent_mark_streamed_delivery(response, turn)
            assert response["already_sent"] is True
            event = MessageEvent(text="q", message_id="q1", source=source)
            assert await runner._hmwa_deliver_turn_response(
                event, source, SimpleNamespace(session_id="s1"), "s1", 1, response, [], text, "", False) is None
        assert transport.calls == [text]
        assert armed == ([] if permanent else [adapter.platform])
        assert len(delivery_ledger.pending_retries()) == (not permanent)
        claimed = delivery_ledger.sweep_failed_for_runtime("telegram", delivery_ledger.time.time() + 3600)
        assert await runner._redeliver_claimed_obligations(claimed) == (not permanent)

    asyncio.run(exercise())
    assert len(transport.calls) == (1 if permanent else 2)


@pytest.mark.parametrize("finalize", [True, False])
def test_only_a_refused_final_settles_a_streamed_reply(finalize):
    """A preview refused for good leaves the answer owed; a new segment starts without the old verdict."""
    refusal = Receipt(False, error="refused", delivered_ids=("m1",), permanent=True)
    _transport, adapter = _scripted(refusal, Receipt(False, error="lost", uncertain=True))

    async def exercise() -> None:
        consumer = GatewayStreamConsumer(adapter, "c", StreamConsumerConfig(cursor=""))
        await consumer._first_send("one", finalize=finalize)
        assert consumer.delivery_uncertain is (not finalize)
        consumer._reset_segment_state()
        await consumer._first_send("two", finalize=True)
        assert consumer.delivery_uncertain is True

    asyncio.run(exercise())


@pytest.mark.parametrize("text, queued", [("refuse", False), ("offline", True)])
def test_cron_does_not_queue_a_permanent_refusal_for_the_reconnect(ferry, monkeypatch, text, queued):
    calls: list[tuple] = []
    monkeypatch.setattr(scheduler_delivery, "_queue_for_live_reconnect", lambda *args: calls.append(args) or True)
    target: Any = SimpleNamespace(
        job={"id": "j1"}, platform=Platform("ferry"), platform_name="ferry", chat_id="c", thread_id=None,
        transport=None, pconfig=PlatformConfig(enabled=True), where="ferry:c", is_relay=False, notify_delivery=False,
        force_document=False, live_error="Not connected", live_retryable=True, standalone_in_flight=False,
        mirror_this_target=False, mirror_text="", origin_user_id=None)
    errors: list[str] = []
    reached = scheduler_delivery._deliver_standalone(target, text, [], [], errors)
    assert errors and (bool(reached), bool(calls)) == (queued, queued)


def test_edit_and_delete_are_separate_abilities(ferry):
    editor = _adapter(name="editor")
    assert type(ferry).edit_message is BasePlatformAdapter.edit_message
    assert type(editor).edit_message is not BasePlatformAdapter.edit_message
    assert type(editor).delete_message is BasePlatformAdapter.delete_message
    assert asyncio.run(ferry.delete_message("c", "m9")) and {"delete": "m9"} in asyncio.run(_log(ferry))
    # Without ``resume`` a token changes nothing: the partial send stays final.
    assert editor._send_retry_is_final(send_result(Receipt(False, delivered_ids=("m1",), resume_token="t")))


def test_the_sender_comes_from_the_bound_session_and_not_the_environment(ferry, monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "stale")
    monkeypatch.setenv("HERMES_SESSION_ID", "stale-id")
    entry = platform_registry.get("ferry")

    def sent() -> list:
        async def both() -> tuple[dict, dict]:
            await ferry.send("c", "x")
            return (await _log(ferry))[-1], await entry.standalone_sender_fn(PlatformConfig(enabled=True), "c", "x")

        row, standalone = asyncio.run(both())
        live = [row["origin"], row["session"], row["delegated"]]
        assert json.loads(standalone["message_id"])[2:] == live
        return live

    monkeypatch.setattr(session_context, "_session_context_engaged", False)
    assert sent() == ["stale", "stale-id", False]
    monkeypatch.setattr(session_context, "_session_context_engaged", True)
    assert sent() == [None, None, False]

    def in_a_turn() -> None:
        session_context.set_session_vars(platform="telegram", session_id="s1")
        assert sent() == ["telegram", "s1", False]
        with delegated_child_context("child"):
            assert sent()[::2] == ["telegram", True]

    contextvars.copy_context().run(in_a_turn)  # clearing the variables would leave them bound for later tests


def _ogg(path: Path, codec: bytes) -> str:
    """The first page of an Ogg stream: a one-entry segment table, then the codec's own header."""
    path.write_bytes(b"OggS" + bytes(22) + b"\x01\x13" + codec + bytes(11))
    return str(path)


def test_an_ogg_voice_note_is_converted_unless_it_holds_opus(ferry, transcoded, tmp_path):
    opus, vorbis = _ogg(tmp_path / "opus.ogg", b"OpusHead"), _ogg(tmp_path / "vorbis.ogg", b"\x01vorbis")
    (tmp_path / "short.ogg").write_bytes(b"OggS")

    async def exercise() -> list[str]:
        for path in (opus, vorbis, str(tmp_path / "short.ogg")):
            await ferry.send_voice("c", path, is_voice=True)
        return [row["file"][0] for row in await _log(ferry)]

    assert asyncio.run(exercise()) == ["opus.ogg", *map(os.path.basename, transcoded)] and len(transcoded) == 2
    assert os.path.exists(opus) and os.path.exists(vorbis)
    sender = platform_registry.get("ferry").standalone_sender_fn
    asyncio.run(sender(PlatformConfig(enabled=True), "c", "", media_files=[(opus, True), (vorbis, True)]))
    assert len(transcoded) == 3


def test_a_live_send_keeps_the_voice_request(ferry, transcoded, tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")

    async def exercise() -> list[str]:
        for voice in (False, True):
            assert (await _send_live_adapter_media(ferry, "c", "", [(str(clip), voice)]))["success"]
        return [row["file"][0] for row in await _log(ferry)]

    assert asyncio.run(exercise()) == ["clip.wav", os.path.basename(transcoded[0])] and clip.exists()


def test_a_live_adapter_without_the_voice_flag_still_gets_the_file(tmp_path):
    clip, sent = tmp_path / "clip.wav", []
    clip.write_bytes(b"RIFF")

    class Older:
        async def send_voice(self, chat_id, audio_path, caption=None, reply_to=None, metadata=None):
            sent.append(audio_path)
            return SendResult(success=True, message_id="1")

    result = asyncio.run(_send_live_adapter_media(Older(), "c", "", [(str(clip), True)]))
    assert result["success"] and sent == [str(clip)]


_TAIL = {"delivered_ids": ("1",), "delivered_text": "one ", "resume_token": "two"}


@pytest.mark.parametrize("resumes, fields, calls", [
    (True, {"error": "HTTP 429 Too Many Requests", "retry_after": 0.01, **_TAIL}, ["edit", "resume"]),
    (True, {"error": "flood_control:0.01", "retry_after": 0.01, **_TAIL}, ["edit", "resume"]),
    (True, {"error": "flood_control:0.01", "retry_after": 0.01, "permanent": True}, ["edit"]),
    (True, {"error": "HTTP 429 Too Many Requests", "retry_after": 600.0, **_TAIL}, ["edit"]),
    (True, {"error": "bad markup"}, ["edit"]),
    (False, {"error": "HTTP 429 Too Many Requests", "retry_after": 0.01, **_TAIL}, ["edit"]),
])
def test_a_final_edit_follows_the_typed_verdict_before_the_error_text(monkeypatch, resumes, fields, calls):
    monkeypatch.setattr("gateway.run_turn_final_reconcile._FLOOD_WAIT_SLACK_SECS", 0.0)
    made = []

    class Editor:
        async def connect(self, dispatch, *, report_failure, is_reconnect):
            return True

        async def disconnect(self):
            pass

        async def get_chat_info(self, chat_id):
            raise NotImplementedError

        async def send(self, message):
            return Receipt(True)

        async def edit(self, chat_id, message_id, text, *, final):
            made.append("edit")
            return Receipt(False, **fields)

    class Resumer(Editor):
        async def resume(self, chat_id, token, *, reply_to):
            made.append("resume")
            return Receipt(True, message_id="2")

    adapter = AdapterFactory("telegram", lambda config: Resumer() if resumes else Editor())(PlatformConfig(enabled=True))
    result = asyncio.run(edit_preview_to_final(adapter, "c", "1", "one two"))
    assert made == calls and result.success == ("resume" in calls)


def test_voice_notes_reach_an_opus_platform_as_opus(ferry, transcoded, tmp_path):
    note = _ogg(tmp_path / "note.ogg", b"OpusHead")

    async def exercise() -> list[dict]:
        await ferry.play_tts("c", "/tmp/reply.mp3")
        await ferry.send_voice("c", note)
        await ferry.send_voice("c", "/tmp/song.mp3", is_voice=False)
        await ferry.send_voice("c", "/tmp/broken.mp3", is_voice=True)
        return await _log(ferry)

    rows = asyncio.run(exercise())
    assert [row["file"][0] for row in rows] == [os.path.basename(transcoded[0]), "note.ogg", "song.mp3", "broken.mp3"]
    assert rows[0]["file"][1] and not os.path.exists(transcoded[0])
    assert Path(transcoded[0]).parent == get_audio_cache_dir()

    sender = platform_registry.get("ferry").standalone_sender_fn
    result = asyncio.run(sender(PlatformConfig(enabled=True), "c", "", media_files=[("/tmp/a.wav", True)]))
    assert json.loads(result["message_id"])[1] == [os.path.basename(transcoded[1]), True]
    assert not os.path.exists(transcoded[1])


def test_the_opus_copy_outlives_a_transport_that_took_the_message_over(transcoded, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    replies = [Receipt(False, final=False), RuntimeError("socket lost")]

    async def send(message: Outbound, settings: PlatformSettings) -> Receipt:
        assert isinstance(message.payload, Media) and os.path.exists(message.payload.source)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    sender = StandaloneSender(send, opus_voice=True)
    for _ in range(2):
        asyncio.run(sender(PlatformConfig(enabled=True), "c", "", media_files=[("/tmp/a.mp3", True)]))
    assert [os.path.exists(copy) for copy in transcoded] == [True, False]


def test_standalone_errors_are_redacted_and_a_refusal_is_not_queued(ferry):
    def send(text: str) -> dict:
        return asyncio.run(platform_registry.get("ferry").standalone_sender_fn(PlatformConfig(enabled=True), "c", text))

    raised, refused = send("raise"), send("refuse")
    for result in (raised, refused):
        assert "api.invalid" in result["error"] and "hunter2secret" not in result["error"]
    assert delivery_state(refused) == NONE and "retryable" not in refused and refused["permanent"] is True


def test_text_direct_passes_a_connected_adapter(ferry, monkeypatch):
    platform = Platform("ferry")
    monkeypatch.setattr("gateway.run._gateway_runner_ref",
                        lambda: SimpleNamespace(adapters={platform: ferry}, _gateway_loop=None))
    result = asyncio.run(_send_to_platform(platform, PlatformConfig(enabled=True), "c", "hello"))
    assert json.loads(result["message_id"])[0] == "standalone"


@pytest.mark.parametrize("fields, message", [
    ({"access_policy_wildcard": True}, "need access_policy"),
    ({"access_policy_case_insensitive": True}, "need access_policy"),
    ({"env_enable_credentials": ("lower",)}, "environment variables"),
    ({"env_value_rules": {"lower": (bool, "no")}}, "environment variables"),
    ({"shared_env_prefixes": ("",)}, "empty prefix"),
])
def test_metadata_that_core_would_misread_is_refused(fields, message):
    with pytest.raises(ValueError, match=message):
        Declaration(name="x", label="X", available=lambda: True, create=lambda services: None, **fields)


def test_text_direct_without_files_and_bad_card_names_are_refused():
    # Core drops the files of a text_direct platform that does not also take media.
    with pytest.raises(ValueError, match="needs media"):
        SendPolicy(text_direct=True)
    with pytest.raises(ValueError, match="environment variables"):
        PlatformDashboard(env_vars=("lower",))
