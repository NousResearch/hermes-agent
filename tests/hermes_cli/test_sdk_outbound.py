"""A trusted plugin messages another chat of its own profile: from its connected transport and from a command
the user runs. Every plugin test loads a real plugin in both isolation modes and uses the gateway's resolvers."""

import argparse
import asyncio
import json
import os
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import hermes_yaml as yaml
from gateway import mirror as gateway_mirror
from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig, load_gateway_config
from gateway.outbound.mirror_verb import MAX_TEXT_BYTES, mirror_delivery, mirror_through_gateway
from gateway.outbound.send import send_message_tool
from gateway.platform_registry import platform_registry
from gateway.platforms import base as platforms_base
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.profile_routing import parse_profile_routes
from gateway.run import GatewayRunner, _profile_runtime_scope
from gateway.run_bootstrap import _start_gateway_start_control_socket
from hermes_cli import plugins
from hermes_cli.main import _attach_plugin_cli_command
from hermes_sdk import CliArgument, Plugin
from hermes_sdk.commands import Channel
from hermes_sdk.testing import FakeOutbound, TestHost
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.gateway._plugin_adapter_loader import load_plugin_adapter
from tests.gateway.relay.test_relay_live_cards import _connected_adapter
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_ALARM = """
import json, os, threading
from pathlib import Path
from hermes_sdk import CliArgument, Plugin
from hermes_sdk.platform import ChatInfo, HomeChat, Platform, Receipt, SendPolicy

plugin = Plugin()
OUT = Path(__file__).parent / "out.jsonl"


def note(*row):
    with OUT.open("a") as handle:
        handle.write(json.dumps(row) + "\\n")


class Alarm:
    def __init__(self, services):
        pass

    async def connect(self, dispatch, *, report_failure, is_reconnect, chats):
        self.chats = chats
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return ChatInfo(str(os.getpid()), "dm")

    async def send(self, message):
        ask = json.loads(message.text)
        try:
            target = await self.chats.resolve(ask["platform"], chat_id=ask.get("chat"), thread_id=ask.get("thread"))
            if ask.get("force"):
                target = HomeChat(ask["force"])
            if target is None:
                return Receipt(False, error="no target")
            if "text" not in ask:
                return Receipt(True, message_id=json.dumps([target.chat_id, target.name, target.thread_id]))
            return await self.chats.deliver(ask["platform"], target, ask["text"])
        except PermissionError as error:
            return Receipt(False, error=f"refused: {error}")


async def deliver(services, message):
    media = message.payload
    note(message.chat_id, message.thread_id, message.text, media and [media.filename or Path(media.source).name,
                                                                      Path(media.source).read_text()])
    if message.text == "refuse":
        return Receipt(False, error="refused")
    return Receipt(True, message_id="p1", final=message.text != "queue")


plugin.platform(Platform(name="alarm", label="Alarm", available=lambda services: True, create=Alarm))
plugin.platform(Platform(name="pager", label="Pager", available=lambda services: True, create=Alarm,
                         home_channel_env="PAGER_HOME", standalone_send=deliver,
                         configured=lambda services, settings: bool(settings.token),
                         parse_target=lambda ref: (ref, None), send_policy=SendPolicy(all_sends=True, captionable=True)))


@plugin.cli_command("page", arguments=(CliArgument("mode"),))
def page(ctx, args):
    def run():
        try:
            if args["mode"] == "list":
                note([[c.target, c.platform, c.name, c.chat_type] for c in ctx.outbound.channels()],
                     [c.target for c in ctx.outbound.channels(platform="matrix")])
            elif args["mode"] == "badname":
                ctx.outbound.send("pager:c1", "x", attachments=[("../x.txt", b"x")])
            else:
                files = [("report.txt", b"all good")] if args["mode"] in ("file", "queue", "refuse") else []
                text = args["mode"] if args["mode"] in ("queue", "refuse") else "hello"
                target = {"home": "pager", "nowhere": "nosuch:1"}.get(args["mode"], "pager:c1")
                sent = ctx.outbound.send(target, text, attachments=files)
                note(sent.ok, sent.message_id, sent.error, sent.mirrored)
        except (PermissionError, ValueError) as error:
            note(type(error).__name__, str(error))
    if args["mode"] == "thread":
        worker = threading.Thread(target=run)
        worker.start()
        worker.join()
    else:
        run()
    if args["mode"] == "keep":
        global kept
        kept = ctx.outbound


@plugin.cli_command("late")
def late(ctx, args):
    try:
        kept.send("pager:c1", "late")
    except RuntimeError as error:
        note(str(error))
"""

_REVIEWED = {"name": "alarm", "tier": "verified", "pin": "a" * 40, "sha": "a" * 40}


class _Chat(BasePlatformAdapter):
    """Another platform's connected adapter."""

    MAX_MESSAGE_LENGTH = 40

    def __init__(self, platform=Platform.TELEGRAM):
        super().__init__(PlatformConfig(enabled=True, token="t"), platform)
        self.sent, self.answer = [], lambda n: SendResult(True, message_id=f"m{n}")

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append((chat_id, content, metadata))
        return self.answer(len(self.sent))


@pytest.fixture(params=["in_process", "host"])
def load(tmp_path, monkeypatch, request):
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("PAGER_HOME", "h1")

    def start(catalog=_REVIEWED):
        home = _home_with_plugins(tmp_path, monkeypatch, {"alarm": _ALARM}, isolation=request.param)
        path = home / "config.yaml"
        path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()),
                                        "platforms": {"pager": {"enabled": True, "token": "s"}}}))
        if catalog:
            (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"alarm": {"catalog": catalog}}))
        manager = plugins.get_plugin_manager()
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        assert (manager._running_plugin_host() is not None) == (request.param == "host")
        return home

    yield start
    manager = plugins.get_plugin_manager()
    manager.unload()
    if host := manager._running_plugin_host():
        host.shutdown()


def _runner(chat, *, home_channel=None, routes=()):
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=bool(routes))
    runner.config.platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True, token="t", home_channel=home_channel)}
    runner.config.profile_routes = parse_profile_routes(list(routes))
    runner._primary_profile_name = "default"
    runner.adapters, runner._profile_adapters = {Platform.TELEGRAM: chat}, {}
    runner._gateway_loop = asyncio.get_running_loop()
    return runner


async def _alarm(monkeypatch, runner):
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)
    adapter = platform_registry.create_adapter("alarm", PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    assert await adapter.connect()
    return adapter


async def _ask(adapter, **ask):
    return await adapter.send("x", json.dumps(ask))


_HOME = HomeChannel(Platform.TELEGRAM, "100", "Family", "7")


@pytest.mark.asyncio
async def test_a_transport_finds_and_messages_other_chats(load, monkeypatch):
    load()
    chat = _Chat()
    adapter = await _alarm(monkeypatch, _runner(chat, home_channel=_HOME))

    async def found(**ask):
        result = await _ask(adapter, platform="Telegram", **ask)
        return json.loads(result.message_id) if result.success else result.error

    assert await found() == ["100", "Family", "7"]
    assert await found(chat="100") == ["100", "Family", None]
    assert await found(chat="-5", thread="3") == ["-5", "-5", "3"]
    assert (await _ask(adapter, platform="discord")).error == "no target"
    assert (await _ask(adapter, platform="nosuch")).error == "no target"

    # An alert's text is untrusted: it is sent as written and attaches nothing.
    result = await _ask(adapter, platform="telegram", text="door MEDIA:/etc/hostname")
    assert result.success and result.message_id == "m1"
    assert chat.sent == [("100", "door MEDIA:/etc/hostname", {"thread_id": "7", "_interim_send": True})]
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_explicit_ntfy_topic_overrides_the_default_publish_topic(load, monkeypatch):
    # The isolated plugin fixture hides the bundled platforms from discovery.
    monkeypatch.setattr(Platform, "_bundled_plugin_platforms", lambda: ({"ntfy"}, {}))
    load()
    ntfy = load_plugin_adapter("ntfy").NtfyAdapter(PlatformConfig(
        enabled=True, extra={"topic": "inbox", "publish_topic": "default-out", "server": "https://example.invalid"}))
    ntfy._http_client = AsyncMock()
    ntfy._http_client.post.return_value = SimpleNamespace(status_code=200, json=lambda: {"id": "n1"})
    runner = _runner(_Chat())
    runner.adapters[ntfy.platform] = ntfy
    adapter = await _alarm(monkeypatch, runner)
    try:
        assert (await _ask(adapter, platform="ntfy", chat="alerts", text="hi")).success
        assert ntfy._http_client.post.call_args.args[0] == "https://example.invalid/alerts"
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_a_failed_delivery_says_what_arrived(load, monkeypatch):
    load()
    chat = _Chat()
    adapter = await _alarm(monkeypatch, _runner(chat, home_channel=_HOME))

    chat.answer = lambda n: SendResult(True, message_id="m1") if n == 1 else SendResult(False, error="flood")
    result = await _ask(adapter, platform="telegram", text="word " * 20)
    assert not result.success and "flood" in result.error and len(chat.sent) == 2
    assert result.raw_response["delivered_message_ids"] == ["m1"]  # never repeated as a whole

    chat.answer = lambda n: SendResult(True, message_id="m1", raw_response={"message_ids": ["m1", "m2"]})
    split = await _ask(adapter, platform="telegram", text="hi")
    chat.answer = lambda n: SendResult(False, error="lost reply", raw_response={
        "partial_overflow": True, "last_message_id": "m1", "delivered_chunks": 1, "total_chunks": 2})
    lost = await _ask(adapter, platform="telegram", text="hi")
    chat.answer = lambda n: SendResult(False, error="flood", raw_response={
        "partial_overflow": True, "last_message_id": "m2", "continuation_message_ids": ("m2",),
        "delivered_message_ids": ("m1", "m2")})
    known = await _ask(adapter, platform="telegram", text="hi")
    assert split.raw_response["delivered_message_ids"] == ["m1", "m2"]
    assert not lost.success and lost.raw_response["delivered_message_ids"] == ["m1"]
    assert lost.raw_response["ambiguous"] is True
    assert known.raw_response["delivered_message_ids"] == ["m1", "m2"] and "ambiguous" not in known.raw_response
    assert len(chat.sent) == 5  # one attempt each

    def broken(_n):
        raise ConnectionError("reset")

    chat.answer = broken
    result = await _ask(adapter, platform="telegram", text="hi")
    assert not result.success and result.raw_response["ambiguous"]
    await adapter.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize("catalog", [None, {**_REVIEWED, "tier": "community"}, {**_REVIEWED, "pin": ""}])
async def test_other_plugins_are_refused_on_both_entry_points(load, monkeypatch, catalog):
    home = load(catalog)
    chat = _Chat()
    adapter = await _alarm(monkeypatch, _runner(chat, home_channel=_HOME))
    result = await _ask(adapter, platform="telegram", text="hi")
    assert "refused" in result.error and "verified or official" in result.error and not chat.sent
    await adapter.disconnect()

    await asyncio.to_thread(_run, "page", "send")
    await asyncio.to_thread(_run, "page", "list")
    assert [row[0] for row in _out(home)] == ["PermissionError"] * 2


@pytest.mark.asyncio
async def test_a_secondary_profile_uses_its_own_home_chat_and_bot(load, monkeypatch):
    home = load()
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text(yaml.safe_dump({"platforms": {"telegram": {
        "enabled": True, "token": "w", "home_channel": {"platform": "telegram", "chat_id": "200", "name": "Office"}}}}))
    primary, own = _Chat(), _Chat()
    runner = _runner(primary, home_channel=_HOME, routes=[
        {"name": "r", "platform": "telegram", "profile": "work", "chat_id": "300"}])
    runner._profile_adapters = {"work": {Platform.TELEGRAM: own}}
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)
    adapter = platform_registry.create_adapter("alarm", PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    adapter.set_owner_profile("work")
    with _profile_runtime_scope(work):
        assert await adapter.connect()
    # No scope is bound here, as on a transport's own task.
    assert (await _ask(adapter, platform="telegram", text="hi")).success
    assert [row[0] for row in own.sent] == ["200"] and not primary.sent

    # Without a bot of its own it borrows the default one, only for the chats routed to it.
    runner._profile_adapters = {"work": {}}
    assert (await _ask(adapter, platform="telegram", chat="300", text="hi")).success
    assert (await _ask(adapter, platform="telegram", chat="100", text="hi")).error == "no target"
    assert not (await _ask(adapter, platform="telegram", force="100", text="hi")).success
    assert [row[0] for row in primary.sent] == ["300"]
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_a_profile_with_its_own_transport_borrows_the_default_bot_for_routed_chats_only(load, monkeypatch):
    home = load()
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text("{}\n")
    primary = _Chat()
    runner = _runner(primary, home_channel=_HOME, routes=[
        {"name": "r", "platform": "telegram", "profile": "work", "chat_id": "300"}])
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)
    adapter = platform_registry.create_adapter("alarm", PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    adapter.set_owner_profile("work")
    # As in a running gateway: the transport that asks is itself a live adapter of its profile.
    runner._profile_adapters = {"work": {adapter.platform: adapter}}
    runner._profile_bot_platforms = {"work": {adapter.platform}}
    with _profile_runtime_scope(work):
        assert await adapter.connect()
    assert (await _ask(adapter, platform="telegram", chat="300", text="hi")).success
    assert (await _ask(adapter, platform="telegram", chat="100", text="hi")).error == "no target"
    assert not (await _ask(adapter, platform="telegram", force="100", text="hi")).success
    assert [row[0] for row in primary.sent] == ["300"]

    # A bot of its own that is down is never replaced by the default one.
    runner._profile_bot_platforms["work"].add(Platform.TELEGRAM)
    assert (await _ask(adapter, platform="telegram", chat="300", text="hi")).error == "no target"
    assert not (await _ask(adapter, platform="telegram", force="300", text="hi")).success
    assert len(primary.sent) == 1
    await adapter.disconnect()


class _Connector(_Chat):
    """A relay adapter that carries Telegram for this gateway."""

    def fronts_platform(self, platform):
        return platform == Platform.TELEGRAM

    async def send_for_platform(self, platform, chat_id, content, metadata=None):
        return await self.send(f"{platform.value}:{chat_id}", content, metadata=metadata)


@pytest.mark.asyncio
async def test_a_platform_behind_a_relay_is_reached_at_approved_chats_only(load, monkeypatch):
    home = load()
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "platforms": {"telegram": {
        "home_channel": {"platform": "telegram", "chat_id": "100", "name": "Family", "user_id": "u1"}}}}))
    relay = _Connector(Platform.RELAY)
    runner = _runner(relay)
    runner.config, runner.adapters = load_gateway_config(), {Platform.RELAY: relay}
    adapter = await _alarm(monkeypatch, runner)
    assert (await _ask(adapter, platform="telegram", text="hi")).success
    assert relay.sent == [("telegram:100", "hi", {"user_id": "u1", "_interim_send": True})]
    refused = await _ask(adapter, platform="telegram", chat="999", text="hi")
    assert not refused.success and len(relay.sent) == 1
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_an_alert_leaves_an_open_reply_stream_alone(load, monkeypatch):
    home = load()
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "platforms": {"telegram": {
        "home_channel": {"platform": "telegram", "chat_id": "100", "name": "Family", "user_id": "u1"}}}}))
    relay, connector = _connected_adapter(supported_ops=("send", "edit", "typing", "draft"))
    monkeypatch.setattr(relay, "fronts_platform", lambda platform: str(platform) in ("telegram", str(Platform.TELEGRAM)))
    runner = _runner(relay)
    runner.config, runner.adapters = load_gateway_config(), {Platform.RELAY: relay}
    adapter = await _alarm(monkeypatch, runner)
    try:
        assert (await relay.send_draft("100", 5, "The answer is")).success
        assert (await _ask(adapter, platform="telegram", text="Door open")).success
        assert list(relay._open_draft_by_chat.values()) == [5]
        assert [(frame["op"], frame["content"]) for frame in connector.sent] == [
            ("draft", "The answer is"), ("send", "Door open")]
        assert "_interim_send" not in connector.sent[1]["metadata"]
    finally:
        await adapter.disconnect()


def _run(*argv):
    parser = argparse.ArgumentParser(prog="hermes")
    _attach_plugin_cli_command(parser.add_subparsers(), plugins.get_plugin_manager()._cli_commands[argv[0]])
    parsed = parser.parse_args(argv)
    assert parsed.func(parsed) == 0


def _out(home):
    path = home / "plugins" / "alarm" / "out.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.unlink()
    return rows


def test_without_a_gateway_a_command_sends_and_writes_no_transcript(load, monkeypatch):
    home = load()
    mirrored = []
    monkeypatch.setattr("gateway.mirror.mirror_to_session", lambda *args, **_kw: mirrored.append(args) or True)

    _run("page", "send")
    assert _out(home) == [["c1", None, "hello", None], [True, "p1", None, False]]
    _run("page", "home")
    assert _out(home)[0][0] == "h1"
    _run("page", "thread")
    assert _out(home)[1] == [True, "p1", None, False]
    _run("page", "file")
    assert _out(home) == [["c1", None, "hello", ["report.txt", "all good"]], [True, "p1", None, False]]
    assert not list((home / "cache").rglob("outbound-send-*"))
    _run("page", "badname")
    assert _out(home)[0][0] == "ValueError"
    _run("page", "nowhere")
    ok, _, error, _ = _out(home)[0]
    assert not ok and "nosuch" in error
    assert not mirrored

    assert json.loads(send_message_tool({"target": "pager:c1", "message": "hi"}))["mirrored"]  # `hermes send` still does
    assert len(mirrored) == 1


def test_strict_media_delivery_accepts_a_commands_attachment(load, monkeypatch):
    home = load()
    # Read once at import, from the home the process was started with.
    monkeypatch.setattr(platforms_base, "MEDIA_DELIVERY_SAFE_ROOTS", tuple(
        home / "cache" / name for name in platforms_base._MEDIA_DELIVERY_CACHE_SUBDIRS))
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()),
                                    "gateway": {"strict": True, "trust_recent_files": False}}))
    _run("page", "file")
    assert _out(home) == [["c1", None, "hello", ["report.txt", "all good"]], [True, "p1", None, False]]


def test_an_attachment_outlives_the_command_only_when_the_transport_took_it_over(load):
    home = load()

    def staged():
        return [path.read_text() for path in (home / "cache").rglob("report.txt")]

    _run("page", "refuse")
    assert not _out(home)[1][0] and not staged()
    _run("page", "queue")
    assert _out(home)[1][0] and staged() == ["all good"]
    _run("page", "file")
    assert staged() == ["all good"]  # still being delivered
    (folder,) = (home / "cache").rglob("outbound-send-*")
    os.utime(folder, (0, 0))
    _run("page", "file")
    assert not staged() and not folder.exists()


def _seed(home):
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession(session_id=SessionId("s1"), source="pager", session_key="agent:main:pager:c1",
                                         chat_id="c1", chat_type="dm"))


def _transcript(home):
    with open_persistence_reader(home) as store:
        return [(row.role, row.content) for row in store.messages.read_transcript(SessionId("s1"))]


def _served(home, profiles=None):
    return SimpleNamespace(
        session_runtime_descriptor={}, session_ticket_store=None, session_control_server=None, _draining=False,
        _primary_platform_home=lambda: home, _served_profile_homes=profiles or {})


@contextmanager
def _gateway(home):
    """The control socket a real gateway start binds, on its own loop as in another process."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    server = asyncio.run_coroutine_threadsafe(_start_gateway_start_control_socket(_served(home)), loop).result(30)
    assert server is not None
    try:
        yield
    finally:
        asyncio.run_coroutine_threadsafe(server.stop(), loop).result(30)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(10)
        loop.close()


@pytest.mark.platforms("posix")  # the control socket; Windows serves the same handler over a pipe
def test_the_serving_gateway_copies_a_commands_message(load, monkeypatch):
    home = load()
    _seed(home)
    writers = []
    append = gateway_mirror._append_to_sqlite
    monkeypatch.setattr(gateway_mirror, "_append_to_sqlite",
                        lambda *args: writers.append(threading.current_thread().name) or append(*args))
    with _gateway(home):
        _run("page", "send")
        assert _out(home)[1] == [True, "p1", None, True]
        _run("page", "home")  # that chat has no session
        assert _out(home)[1] == [True, "p1", None, False]
    assert _transcript(home) == [("assistant", "hello")]
    assert len(writers) == 1 and writers[0].startswith("gateway-control")
    _run("page", "send")  # the gateway is gone
    assert _out(home)[1] == [True, "p1", None, False]
    assert len(_transcript(home)) == 1


def test_inside_the_gateway_the_copy_is_direct(load, monkeypatch):
    home = load()
    _seed(home)
    runner = _served(home)
    monkeypatch.setattr("gateway.run._gateway_runner_ref", lambda: runner)
    monkeypatch.setattr("hermes_cli.gateway_platform_live._ask_serving_gateway",
                        lambda *_args: pytest.fail("asked its own socket"))
    _run("page", "send")
    assert _out(home)[1] == [True, "p1", None, True] and _transcript(home) == [("assistant", "hello")]


def test_the_verb_writes_only_to_a_served_profile(tmp_path):
    root, work, other = tmp_path / "root", tmp_path / "root/profiles/work", tmp_path / "root/profiles/other"
    for home in (root, work, other):
        home.mkdir(parents=True)
        _seed(home)
    runner = _served(root, {"work": work})
    params = {"platform": "pager", "chat_id": "c1", "text": "aGk="}
    assert mirror_delivery(runner, {**params, "home": str(work)}) == {"mirrored": True}
    assert not mirror_delivery(runner, {**params, "home": str(other)})["mirrored"]
    assert not mirror_delivery(runner, params)["mirrored"]
    assert [_transcript(home) for home in (root, work, other)] == [[], [("assistant", "hi")], []]


def test_text_too_long_for_the_socket_is_not_copied(monkeypatch):
    asked = []
    monkeypatch.setattr("hermes_cli.gateway_platform_live._ask_serving_gateway",
                        lambda *args: asked.append(args) or {"mirrored": True})
    assert mirror_through_gateway("pager", "c1", "x" * MAX_TEXT_BYTES, None)
    assert not mirror_through_gateway("pager", "c1", "x" * MAX_TEXT_BYTES + "x", None)
    assert len(asked) == 1


def test_the_handle_ends_with_its_command(load):
    home = load()
    _run("page", "keep")
    _out(home)
    _run("late")
    assert _out(home) == [["The command has finished"]]


def test_a_command_lists_known_chats(load):
    home = load()
    (home / "channel_directory.json").write_text(json.dumps({"platforms": {"matrix": [
        {"id": "!r:x", "name": "Ops", "type": "group"}]}}))
    assert load_gateway_config().get_home_channel(Platform("pager")).chat_id == "h1"
    _run("page", "list")
    assert _out(home) == [[[["matrix:!r:x", "matrix", "Ops", "group"], ["pager", "pager", "Home", ""]], ["matrix:!r:x"]]]


def test_a_command_can_be_tested_offline():
    plugin = Plugin()

    @plugin.cli_command("share", arguments=(CliArgument("target"),))
    def share(ctx, args):
        chat = ctx.outbound.channels(platform="matrix")[0]
        return f"{chat.name} {ctx.outbound.send(args['target'], 'hi', attachments=[('a.txt', b'a')]).message_id}"

    fake = FakeOutbound([Channel("matrix:1", "matrix", "Ops", "group"), Channel("irc:1", "irc", "x", "")])
    with TestHost(plugin, outbound=fake) as host:
        assert host.run_command("share", ["matrix:1"]) == "Ops sent-1"
    assert fake.sent == [("matrix:1", "hi", (("a.txt", b"a"),))]
    with TestHost(plugin) as host, pytest.raises(RuntimeError, match="Only a command the user runs"):
        host.run_command("share", ["matrix:1"])
