"""Exercise plugin transports through the same registry and dispatch path as gateway traffic."""

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest

from approval import clarify_gateway
from gateway.config import PlatformConfig
from gateway.platform_registry import (
    AdapterFactory, ApprovalCard, Attachment, ChatInfo, ClarifyCard, Dispatch, Inbound, Media,
    Outbound, PlatformEntry, Receipt, ReportFailure, platform_registry,
)
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent, MessageType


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
