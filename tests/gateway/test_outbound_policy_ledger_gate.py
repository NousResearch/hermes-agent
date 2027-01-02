"""The delivery ledger's outbound-policy gate.

A platform adapter may refuse an outbound chat (``BasePlatformAdapter.outbound_policy_refusal``).
That refusal has to be settled BEFORE the delivery obligation is recorded: a ledger row the
redelivery sweep can still act on is exactly what a refused send must not leave behind, and
the refusal has to come back marked permanent so the ledger settles it instead of retrying it.

The gate is platform-generic; WhatsApp's own policy (no AI replies in personal DMs) is
exercised in ``test_whatsapp_dm_outbound_gate.py``.
"""

from __future__ import annotations

from typing import Optional

import pytest

from gateway.config import Platform
from gateway.dead_targets import refused_for_good
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.base_delivery_ledger import ledger_attempted, ledger_bracket
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def _event(chat_id: str) -> MessageEvent:
    return MessageEvent(
        text="hello",
        message_id="msg-1",
        source=SessionSource(platform=Platform.WHATSAPP, chat_id=chat_id),
    )


class _FakeAdapter:
    """The methods the delivery bracket needs, plus the policy hook under test."""

    name = "fake"

    def __init__(self, refusal: Optional[str] = None, *, raises: bool = False,
                 has_hook: bool = True) -> None:
        self._refusal = refusal
        self._raises = raises
        self.recorded: list[dict] = []
        self.finalized: list[tuple] = []
        if not has_hook:
            # An adapter that predates the seam: the bracket must not care about it.
            self.outbound_policy_refusal = None

    def _final_delivery_adapter(self, source):
        return self

    async def outbound_policy_refusal(self, source):
        if self._raises:
            raise RuntimeError("policy backend unavailable")
        return self._refusal

    def _final_delivery_metadata(self, source, metadata):
        return dict(metadata)

    async def _record_delivery_obligation(self, event, session_key, text_content,
                                          delivery_adapter, is_ephemeral_response,
                                          routing_metadata=None):
        self.recorded.append({"session_key": session_key, "text": text_content})
        return "obligation-1"

    async def _finalize_delivery_obligation(self, obligation_id, result, event, delivery_adapter):
        self.finalized.append((obligation_id, result))


async def _send_ok(delivery_adapter, obligation_id, metadata):
    return SendResult(success=True, message_id="sent-1")


@pytest.mark.asyncio
async def test_a_refused_chat_never_reaches_the_ledger():
    """The refusal lands BEFORE the obligation row: nothing recorded, nothing sent."""
    adapter = _FakeAdapter(refusal="outbound to this chat is denied by policy")
    sends: list[tuple] = []

    async def _send(delivery_adapter, obligation_id, metadata):
        sends.append((delivery_adapter, obligation_id, metadata))
        return SendResult(success=True)

    result, delivery_adapter = await ledger_bracket(
        adapter, _event("123456789@lid"), "session-1", "hello", _send)

    assert adapter.recorded == []
    assert sends == []
    assert result.success is False
    assert result.error == "outbound to this chat is denied by policy"
    assert result.raw_response["permanent"] is True
    # The marker the ledger reads to settle the row instead of redelivering it.
    assert refused_for_good(result) is True
    assert delivery_adapter is adapter


@pytest.mark.asyncio
async def test_an_allowed_chat_is_ledgered_and_sent_as_before():
    adapter = _FakeAdapter(refusal=None)
    sends: list[tuple] = []

    async def _send(delivery_adapter, obligation_id, metadata):
        sends.append((delivery_adapter, obligation_id, metadata))
        return SendResult(success=True, message_id="sent-1")

    result, _ = await ledger_bracket(
        adapter, _event("120363000000000000@g.us"), "session-1", "hello", _send)

    assert len(adapter.recorded) == 1
    assert adapter.recorded[0]["text"] == "hello"
    assert len(sends) == 1
    assert sends[0][1] == "obligation-1"
    assert result.success is True
    assert adapter.finalized and adapter.finalized[0][0] == "obligation-1"


@pytest.mark.asyncio
async def test_a_policy_that_cannot_be_evaluated_refuses_the_send():
    """A policy that raises must not silently let the message out."""
    adapter = _FakeAdapter(raises=True)
    sends: list[tuple] = []

    async def _send(delivery_adapter, obligation_id, metadata):
        sends.append((delivery_adapter, obligation_id, metadata))
        return SendResult(success=True)

    result, _ = await ledger_bracket(
        adapter, _event("123456789@lid"), "session-1", "hello", _send)

    assert adapter.recorded == []
    assert sends == []
    assert result.success is False
    assert result.raw_response["permanent"] is True


@pytest.mark.asyncio
async def test_an_adapter_without_the_seam_is_unchanged():
    """Platforms without an outbound policy keep sending and keep ledgering."""
    adapter = _FakeAdapter(has_hook=False)
    sends: list[tuple] = []

    async def _send(delivery_adapter, obligation_id, metadata):
        sends.append((delivery_adapter, obligation_id, metadata))
        return SendResult(success=True)

    result, _ = await ledger_bracket(
        adapter, _event("123456789@lid"), "session-1", "hello", _send)

    assert len(adapter.recorded) == 1
    assert len(sends) == 1
    assert result.success is True


@pytest.mark.asyncio
async def test_a_refused_final_saves_no_row_to_redeliver():
    """``ledger_attempted_final`` (a final whose outcome is unknown) saves no row either."""
    adapter = _FakeAdapter(refusal="outbound to this chat is denied by policy")

    saved = await ledger_attempted(
        adapter, _event("123456789@lid"), "session-1", "hello", "outcome unknown")

    assert saved is False
    assert adapter.recorded == []


@pytest.mark.asyncio
async def test_the_base_hook_allows_every_chat_by_default():
    """Every platform without a policy behaves exactly as it did before."""
    source = SessionSource(platform=Platform.WHATSAPP, chat_id="123456789@lid")

    assert await BasePlatformAdapter.outbound_policy_refusal(object(), source) is None
