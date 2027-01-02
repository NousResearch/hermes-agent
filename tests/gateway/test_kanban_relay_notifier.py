"""Regression for #180906: persisted Kanban subscriptions use their logical transport."""
import asyncio

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.delivery import resolve_delivery_transport
from gateway.kanban_watchers_notifier import _KanbanNotification, _notifier_collect
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_notify as kbn
from tests.gateway.test_kanban_routed_transport import (
    completion, setup_runner, unseen,
)


class RecordingAdapter:
    supports_async_delivery = True

    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append((chat_id, text, metadata or {}))

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


class RecordingRelay(RecordingAdapter):
    platform = Platform.RELAY

    def __init__(self, *fronted):
        super().__init__()
        self.fronted = set(fronted)

    def fronts_platform(self, platform):
        return platform in self.fronted

    async def send(self, *args, **kwargs):
        pytest.fail("A durable relay notification needs the explicit logical platform")

    async def send_for_platform(self, platform, chat_id, text, metadata=None):
        self.sent.append((platform, chat_id, text, metadata or {}))


def collect(runner):
    return _notifier_collect(runner, kb, notifier_profile="default", gc_due=False, gc_retention_days=30)


async def deliver(runner, rows):
    for row in rows:
        await _KanbanNotification(runner, row, platform_cls=Platform, sub_fail_counts={}).deliver()


def setup_single(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "synthetic-kanban.db"))
    kb.init_db()
    with kbc.connect() as conn:
        task = kb.create_task(conn, title="synthetic completion", assignee="worker")
        kbn.add_notify_sub(conn, task_id=task, platform="telegram", chat_id="synthetic-chat",
                           user_id="synthetic-user", delivery_mode="notify")
        kb.complete_task(conn, task, summary="finished")
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner._kanban_dispatcher_lock_handle = object()
    runner._primary_profile_name = "default"
    return runner, task


def pending(task):
    with kbc.connect() as conn:
        return kbn.unseen_events_for_sub(conn, task_id=task, platform="telegram", chat_id="synthetic-chat",
                                       thread_id="", kinds=["completed"])[1]


@pytest.mark.parametrize("route", ["native", "relay-fronting", "relay-unrelated", "native-and-relay"])
def test_notifier_transport_parity(tmp_path, monkeypatch, route):
    runner, task = setup_single(tmp_path, monkeypatch)
    native = RecordingAdapter()
    relay = RecordingRelay() if route == "relay-unrelated" else RecordingRelay(Platform.TELEGRAM)
    runner.adapters = {}
    if route in {"native", "native-and-relay"}:
        runner.adapters[Platform.TELEGRAM] = native
    if route != "native":
        runner.adapters[Platform.RELAY] = relay
    expected = route != "relay-unrelated"
    assert (resolve_delivery_transport(Platform.TELEGRAM, runner.config, runner.adapters) is not None) == expected
    rows = collect(runner)
    asyncio.run(deliver(runner, rows))
    assert len(rows) == len(native.sent) + len(relay.sent) == int(expected)
    assert bool(pending(task)) == (not expected)
    if route == "relay-fronting":
        platform, chat, text, metadata = relay.sent[0]
        assert (platform, chat) == (Platform.TELEGRAM, "synthetic-chat")
        assert task in text
        assert metadata["user_id"] == "synthetic-user"
        assert metadata["_interim_send"] is True
    else:
        assert relay.sent == []
    assert not collect(runner)


def test_relay_disconnect_before_delivery_rewinds(tmp_path, monkeypatch):
    runner, task = setup_single(tmp_path, monkeypatch)
    relay = RecordingRelay(Platform.TELEGRAM)
    runner.adapters = {Platform.RELAY: relay}
    rows = collect(runner)
    assert len(rows) == 1
    relay.fronted.clear()
    asyncio.run(deliver(runner, rows))
    assert relay.sent == []
    assert pending(task)


def test_relay_routed_profile_preserves_owner_and_logical_platform(tmp_path, monkeypatch):
    runner = setup_runner(tmp_path, monkeypatch)
    relay = RecordingRelay(Platform.DISCORD)
    runner.adapters = {Platform.RELAY: relay}
    artifacts = []

    async def record_artifact_delivery(**kwargs):
        artifacts.append(kwargs)

    runner._deliver_kanban_artifacts = record_artifact_delivery
    good = completion()
    foreign = completion(profile="other")
    rows = collect(runner)
    assert [row["task"].id for row in rows] == [good]
    asyncio.run(deliver(runner, rows))
    assert len(relay.sent) == len(relay.handled) == len(artifacts) == 1
    platform, chat, _, metadata = relay.sent[0]
    assert (platform, chat, metadata["profile"], metadata["scope_id"]) == (
        Platform.DISCORD, "post", "yuki", "guild")
    assert relay.handled[0].source.platform == Platform.DISCORD
    assert relay.handled[0].source.profile == "yuki"
    assert artifacts[0]["metadata"]["_relay_logical_platform"] == "discord"
    assert not unseen(good)
    assert unseen(foreign)
    assert not collect(runner)


def test_cold_real_relay_adapter_sends_explicit_platform(tmp_path, monkeypatch):
    from gateway.config import PlatformConfig
    from gateway.relay.adapter import RelayAdapter
    from tests.gateway.relay.test_relay_format_hints import FakeTransport, _descriptor

    runner, task = setup_single(tmp_path, monkeypatch)
    transport = FakeTransport(identities=[("slack", "slack-bot"), ("telegram", "telegram-bot")])
    relay = RelayAdapter(PlatformConfig(enabled=True), _descriptor(), transport=transport)
    runner.adapters = {Platform.RELAY: relay}
    assert relay._platform_by_chat == {}

    asyncio.run(deliver(runner, collect(runner)))
    assert len(transport.frames) == 1
    frame, platform = transport.frames[0]
    assert (platform, frame["op"], frame["chat_id"]) == ("telegram", "send", "synthetic-chat")
    assert frame["metadata"]["user_id"] == "synthetic-user"
    assert "_interim_send" not in frame["metadata"]
    assert task in frame["content"]
    assert not pending(task)
