"""Exercise plugin transports through the same registry and dispatch path as gateway traffic."""

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest

from approval import clarify_gateway
from gateway.config import Platform, PlatformConfig
from gateway.platform_registry import (
    AdapterFactory, ApprovalCard, Attachment, ChatInfo, ClarifyCard, Dispatch, Inbound, Media,
    Outbound, PlatformEntry, Receipt, ReportFailure, platform_registry,
)
from gateway.platform_adapter import PolicyEnv
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_identity import replace_source


class Channel:
    def __init__(self) -> None:
        self.messages: list[Outbound] = []
        self.dispatch: Dispatch | None = None
        self.failed: ReportFailure | None = None

    async def connect(self, dispatch: Dispatch, *, report_failure: ReportFailure, is_reconnect: bool) -> bool:
        self.failed = report_failure
        self.dispatch = dispatch
        return True

    async def disconnect(self) -> None:
        self.dispatch = None

    async def get_chat_info(self, chat_id: str) -> ChatInfo:
        return ChatInfo(chat_id, "group")

    async def send(self, message: Outbound) -> Receipt:
        self.messages.append(message)
        if message.text.startswith("```"):
            return Receipt(False, error="full message refused")
        return Receipt(True, message_id="sent")


@pytest.fixture
def channel() -> Iterator[tuple[Channel, BasePlatformAdapter]]:
    transport = Channel()
    name = "fixture-channel"
    factory = AdapterFactory(name, lambda config: transport, cards=True)
    entry = PlatformEntry(name, "Fixture", factory, lambda: True, source="plugin")
    previous = platform_registry.snapshot_registration(name)
    platform_registry.register(entry)
    try:
        adapter = platform_registry.create_adapter(name, PlatformConfig(enabled=True))
        assert isinstance(adapter, BasePlatformAdapter)
        yield transport, adapter
    finally:
        platform_registry.restore_registration(name, (entry, None), previous)


@pytest.mark.asyncio
async def test_threaded_document_reaches_the_gateway_and_reply_keeps_its_target(
    channel: tuple[Channel, BasePlatformAdapter], tmp_path: Path,
) -> None:
    transport, adapter = channel
    received = asyncio.Queue[MessageEvent]()

    async def handle(event: MessageEvent) -> None:
        received.put_nowait(event)

    path = tmp_path / "note.txt"
    path.write_text("note")
    adapter.set_message_handler(handle)
    assert await adapter.connect() and adapter.is_connected
    try:
        dispatch = transport.dispatch
        assert dispatch is not None
        await dispatch(Inbound(
            "room", "sender", "see note", message_id="m1", thread_id="t", chat_type="group",
            kind="document", media=(Attachment(str(path), "text/plain", False),),
        ))
        event = await asyncio.wait_for(received.get(), 5)
        assert (event.source.chat_id, event.source.thread_id, event.source.user_id) == ("room", "t", "sender")
        assert event.message_type is MessageType.DOCUMENT and event.media_text_inlined == [False]
        assert event.media_urls == [str(path)] and event.media_types == ["text/plain"]
        result = await adapter.send_document("room", str(path), "copy", "reply.txt", event.message_id,
                                             {"thread_id": event.source.thread_id})
        assert result.success and result.message_id == "sent"
        assert transport.messages[-1] == Outbound("room", "copy", "m1", "t", Media("document", str(path), "reply.txt"))
    finally:
        await adapter.cancel_background_tasks()
        await adapter.disconnect()
    assert not adapter.is_connected and transport.dispatch is None
    with pytest.raises(RuntimeError, match="closed"):
        await dispatch(Inbound("room", "sender", "late delivery"))


@pytest.mark.asyncio
async def test_listener_failure_only_retires_its_own_connection(channel: tuple[Channel, BasePlatformAdapter]) -> None:
    transport, adapter = channel
    failures: list[tuple[str, bool]] = []

    async def recover(failed: BasePlatformAdapter) -> None:
        failures.append((failed.fatal_error_message, failed.fatal_error_retryable))

    adapter.set_fatal_error_handler(recover)
    assert await adapter.connect()
    report, dispatch = transport.failed, transport.dispatch
    assert report and dispatch
    await report("socket lost", retryable=True)
    assert not adapter.is_connected and failures == [("socket lost", True)]
    with pytest.raises(RuntimeError, match="closed"):
        await dispatch(Inbound("room", "user", "late"))
    assert await adapter.connect(is_reconnect=True)
    await report("stale", retryable=False)
    assert adapter.is_connected and not adapter.has_fatal_error
    assert transport.failed
    await transport.failed("account disabled", retryable=False)
    assert failures == [("socket lost", True), ("account disabled", False)]
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_card_keeps_the_request_and_only_the_permitted_actions(channel: tuple[Channel, BasePlatformAdapter]) -> None:
    transport, adapter = channel
    await adapter.send_exec_approval("room", "echo ok", "sk", allow_session=False, request_id="first")
    card = transport.messages[-1].payload
    assert isinstance(card, ApprovalCard) and card.request_id == "first"
    assert [action for _, action, _ in card.actions] == ["once", "deny"]
    await adapter.send_exec_approval("room", "echo " + "a" * 5000, "sk", request_id="second")
    card = transport.messages[-1].payload
    assert isinstance(card, ApprovalCard) and card.request_id == "second"
    assert [action for _, action, _ in card.actions] == ["deny"]


@pytest.mark.asyncio
async def test_clarification_keeps_multiselect_and_rejects_expired_prompts(channel: tuple[Channel, BasePlatformAdapter]) -> None:
    transport, adapter = channel
    choices = ["one", "two"]
    clarify_gateway.register("q", "sk", "Which?", choices, multi_select=True)
    try:
        await adapter.send_clarify("room", "Which?", choices, "q", "sk")
        assert transport.messages[-1].payload == ClarifyCard("sk", "q", ("one", "two"), True)
    finally:
        clarify_gateway.clear_session("sk")
    assert not (await adapter.send_clarify("room", "Which?", choices, "q", "sk")).success
    assert len(transport.messages) == 1


class LimitedChannel(Channel):
    def toolsets_for_chat(self, chat_id: str, chat_type: str) -> list[str] | None:
        return ["web"] if chat_id == "guests" else None


def test_a_chat_limit_holds_wherever_its_conversation_continues() -> None:
    name = "limited-channel"
    factory = AdapterFactory(name, lambda config: LimitedChannel(), limits_chats=True)
    entry = PlatformEntry(name, "Limited", factory, lambda: True, source="plugin")
    previous = platform_registry.snapshot_registration(name)
    platform_registry.register(entry)
    try:
        config = PlatformConfig(enabled=True)
        adapter = platform_registry.create_adapter(name, config)
        assert adapter is not None
        runner = object.__new__(GatewayRunner)
        # The apps' own adapter answers a conversation that its chat moved past, and knows no limit.
        apps = AdapterFactory("local", lambda config: Channel())(config)
        runner.adapters = {Platform(name): adapter, Platform.LOCAL: apps}
        saved = {"platform_toolsets": {name: ["web", "file"]}}

        def resolve(chat_id: str, **changes: str) -> list[str]:
            source = replace_source(adapter.build_source(chat_id=chat_id, chat_type="group"), **changes)
            return runner._resolve_enabled_toolsets_for_source(saved, source, name)

        detached = {"detached_route": "agent:main:detached:s1"}
        assert resolve("guests") == resolve("guests", **detached) == ["web"]
        assert resolve("staff") == resolve("staff", **detached) == ["file", "web"]
        # A retryable fatal error pops the adapter. A platform known to limit chats gives the
        # turn no tools instead of the platform's own.
        source = replace_source(adapter.build_source(chat_id="staff", chat_type="group"))
        source._transport_adapter_ref = None
        runner.adapters = {}
        assert runner._resolve_enabled_toolsets_for_source(saved, source, name) == []
    finally:
        platform_registry.restore_registration(name, (entry, None), previous)


def _resolve_on(name: str, saved: dict) -> list[str]:
    """What a turn on ``name``'s chat resolves to with no adapter connected: the declaration on the
    registration, not a successful build, is what closes the turn's tools."""
    runner = object.__new__(GatewayRunner)
    runner._delivery_adapter_for = lambda source: None
    source = SessionSource(platform=Platform(name), chat_id="staff", chat_type="group", user_id="ann")
    return runner._resolve_enabled_toolsets_for_source(saved, source, name)


def test_a_platform_that_failed_to_build_still_limits_its_chats() -> None:
    """A creation failure leaves nothing to discover a limit from; the declaration still closes."""
    name = "failing-channel"

    def _no_credentials(config):
        raise RuntimeError("no token")

    factory = AdapterFactory(name, _no_credentials, limits_chats=True)
    entry = PlatformEntry(name, "Failing", factory, lambda: True, source="plugin")
    previous = platform_registry.snapshot_registration(name)
    platform_registry.register(entry)
    try:
        assert platform_registry.create_adapter(name, PlatformConfig(enabled=True)) is None
        assert _resolve_on(name, {"platform_toolsets": {name: ["web", "file"]}}) == []
    finally:
        platform_registry.restore_registration(name, (entry, None), previous)


def test_a_profile_without_its_own_registration_inherits_the_limit() -> None:
    """One profile's plugin limits the platform and another profile has no entry of its own: the
    any-scope lookup finds the declaration and the second profile's turns fail closed."""
    name = "cross-profile-channel"
    factory = AdapterFactory(name, lambda config: LimitedChannel(), limits_chats=True)
    entry = PlatformEntry(name, "CrossProfile", factory, lambda: True, source="plugin")
    previous = platform_registry.snapshot_registration(name, scope="other-profile")
    platform_registry.register(entry, scope="other-profile")
    try:
        assert platform_registry.loaded_entry_any_scope(name) is entry
        assert not platform_registry.is_registered(name)  # the current profile has no entry of its own
        Platform._add_pseudo_member(name)  # cached once any profile's turn created it
        assert _resolve_on(name, {"platform_toolsets": {name: ["web", "file"]}}) == []
    finally:
        platform_registry.restore_registration(name, (entry, None), previous, scope="other-profile")


def test_the_base_positional_factory_call_still_resolves_its_fields() -> None:
    """``limits_chats`` sits at the end of ``AdapterFactory``: a caller valid on the base, passing
    ``PolicyEnv()`` positionally, keeps its fields where they were."""
    factory = AdapterFactory("positional-parity", lambda config: Channel(), False, False, False, PolicyEnv())
    assert factory.limits_chats is False and isinstance(factory.policy_env, PolicyEnv)
