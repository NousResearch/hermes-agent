"""Tests for text message batching across all gateway adapters.

When a user sends a long message, the messaging client splits it at the
platform's character limit.  Each adapter should buffer rapid successive
text messages from the same session and aggregate them before dispatching.

Also checks the separate outbound anchor and quoted-message context on WhatsApp.
"""

import asyncio
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SessionSource, _reply_anchor_for_event, merge_pending_message_event
from gateway.platforms.event import MessageEvent, MessageType
from tests.waiting import async_wait_until


# =====================================================================
# Helpers
# =====================================================================

def _make_event(
    text: str,
    platform: Platform,
    chat_id: str = "12345",
    msg_type: MessageType = MessageType.TEXT,
    msg_id: Optional[str] = None,
    reply_to_id: Optional[str] = None,
    reply_to_text: Optional[str] = None,
    reply_to_author_id: Optional[str] = None,
) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=msg_type,
        source=SessionSource(platform=platform, chat_id=chat_id, chat_type="dm"),
        message_id=msg_id,
        reply_to_message_id=reply_to_id,
        reply_to_text=reply_to_text,
        reply_to_author_id=reply_to_author_id,
    )


async def _wait_for_flush(adapter) -> None:
    await asyncio.wait_for(
        asyncio.gather(*adapter._pending_text_batch_tasks.values()), timeout=5.0
    )


@pytest.fixture
def whatsapp_text_batch_policy():
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins import discover_plugins

    discover_plugins()
    # Discovery leases the lazy loader. The gateway resolves it before creating an adapter.
    assert platform_registry.get(Platform.WHATSAPP.value) is not None


# =====================================================================
# Discord text batching
# =====================================================================

def _make_discord_adapter():
    """Create a minimal DiscordAdapter for testing text batching."""
    from plugins.platforms.discord.adapter import DiscordAdapter

    config = PlatformConfig(enabled=True, token="test-token")
    adapter = object.__new__(DiscordAdapter)
    adapter._platform = adapter.platform = Platform.DISCORD
    adapter.config = config
    adapter._pending_text_batches = {}
    adapter._pending_text_batch_tasks = {}
    adapter._text_batch_delay_seconds = 0.1  # fast for tests
    adapter._text_batch_split_delay_seconds = 0.3  # fast for tests
    adapter._active_sessions = {}
    adapter._pending_messages = {}
    adapter._message_handler = AsyncMock()
    adapter.handle_message = AsyncMock()
    return adapter


class TestDiscordTextBatching:
    @pytest.mark.asyncio
    async def test_single_message_dispatched_after_delay(self):
        adapter = _make_discord_adapter()
        event = _make_event("hello world", Platform.DISCORD)

        adapter._enqueue_text_event(event)

        # Not dispatched yet
        adapter.handle_message.assert_not_called()

        await _wait_for_flush(adapter)

        adapter.handle_message.assert_called_once()
        dispatched = adapter.handle_message.call_args[0][0]
        assert dispatched.text == "hello world"

    @pytest.mark.asyncio
    async def test_split_messages_aggregated(self):
        """Two rapid messages from the same chat should be merged."""
        adapter = _make_discord_adapter()

        adapter._enqueue_text_event(_make_event("Part one of a long", Platform.DISCORD, msg_id="discord-a"))
        await asyncio.sleep(0.02)
        adapter._enqueue_text_event(_make_event("message that was split.", Platform.DISCORD, msg_id="discord-b"))

        adapter.handle_message.assert_not_called()

        await _wait_for_flush(adapter)

        adapter.handle_message.assert_called_once()
        dispatched = adapter.handle_message.call_args[0][0]
        assert "Part one" in dispatched.text
        assert "split" in dispatched.text
        assert _reply_anchor_for_event(dispatched) == "discord-a"


# =====================================================================
# Matrix text batching
# =====================================================================

def _make_matrix_adapter():
    """Create a minimal MatrixAdapter for testing text batching."""
    from plugins.platforms.matrix.adapter import MatrixAdapter

    config = PlatformConfig(enabled=True, token="test-token")
    adapter = object.__new__(MatrixAdapter)
    adapter._platform = adapter.platform = Platform.MATRIX
    adapter.config = config
    adapter._pending_text_batches = {}
    adapter._pending_text_batch_tasks = {}
    adapter._text_batch_delay_seconds = 0.1
    adapter._text_batch_split_delay_seconds = 0.3
    adapter._active_sessions = {}
    adapter._pending_messages = {}
    adapter._message_handler = AsyncMock()
    adapter.handle_message = AsyncMock()
    return adapter


class TestMatrixTextBatching:
    @pytest.mark.asyncio
    async def test_single_message_dispatched_after_delay(self):
        adapter = _make_matrix_adapter()
        event = _make_event("hello world", Platform.MATRIX)

        adapter._enqueue_text_event(event)

        adapter.handle_message.assert_not_called()
        await _wait_for_flush(adapter)

        adapter.handle_message.assert_called_once()
        assert adapter.handle_message.call_args[0][0].text == "hello world"

    @pytest.mark.asyncio
    async def test_split_messages_aggregated(self):
        adapter = _make_matrix_adapter()

        adapter._enqueue_text_event(_make_event("first part", Platform.MATRIX))
        await asyncio.sleep(0.02)
        adapter._enqueue_text_event(_make_event("second part", Platform.MATRIX))

        adapter.handle_message.assert_not_called()
        await _wait_for_flush(adapter)

        adapter.handle_message.assert_called_once()
        text = adapter.handle_message.call_args[0][0].text
        assert "first part" in text
        assert "second part" in text

    @pytest.mark.asyncio
    async def test_two_senders_in_shared_thread_never_share_a_batch(self):
        """A shared thread keys one session for every participant; a second sender's text inside
        the batch window is its own turn under its own source, not part of the first sender's."""
        adapter = _make_matrix_adapter()

        adapter._enqueue_text_event(_thread_event("alice part one", "@alice:matrix.org"))
        adapter._enqueue_text_event(_thread_event("bob text", "@bob:matrix.org"))
        assert len(adapter._pending_text_batches) == 2
        adapter._enqueue_text_event(_thread_event("alice part two", "@alice:matrix.org"))

        assert await _dispatched_after_flush(adapter) == [
            ("@alice:matrix.org", "alice part one\nalice part two"), ("@bob:matrix.org", "bob text")]

    @pytest.mark.asyncio
    async def test_same_sender_in_shared_thread_still_batches(self):
        adapter = _make_matrix_adapter()

        adapter._enqueue_text_event(_thread_event("first part", "@alice:matrix.org"))
        adapter._enqueue_text_event(_thread_event("second part", "@alice:matrix.org"))

        assert await _dispatched_after_flush(adapter) == [("@alice:matrix.org", "first part\nsecond part")]

    @pytest.mark.asyncio
    async def test_flushing_one_senders_batch_leaves_the_other_pending(self):
        """A caller that takes one sender's batch by its key gets that sender's text only; the other
        participant's batch keeps waiting (``/mute`` flushes every batch in the chat: test_chat_mute.py)."""
        adapter = _make_matrix_adapter()
        alice, bob = _thread_event("alice text", "@alice:matrix.org"), _thread_event("bob text", "@bob:matrix.org")
        adapter._enqueue_text_event(alice)
        adapter._enqueue_text_event(bob)

        await adapter._flush_text_batch_now(adapter._text_batch_key(bob))

        dispatched = [(call.args[0].source.user_id, call.args[0].text) for call in adapter.handle_message.call_args_list]
        assert dispatched == [("@bob:matrix.org", "bob text")]
        assert [event.text for event in adapter._pending_text_batches.values()] == ["alice text"]
        for task in adapter._pending_text_batch_tasks.values():
            task.cancel()

    @pytest.mark.asyncio
    async def test_key_override_without_sender_still_keeps_senders_apart(self):
        """An adapter whose own batch key omits the sender still never merges two senders."""
        adapter = _make_matrix_adapter()
        adapter._text_batch_key = lambda event: "matrix:!room:matrix.org"

        adapter._enqueue_text_event(_thread_event("alice part one", "@alice:matrix.org"))
        adapter._enqueue_text_event(_thread_event("bob text", "@bob:matrix.org"))
        adapter._enqueue_text_event(_thread_event("alice part two", "@alice:matrix.org"))

        assert await _dispatched_after_flush(adapter) == [
            ("@alice:matrix.org", "alice part one\nalice part two"), ("@bob:matrix.org", "bob text")]

    @pytest.mark.asyncio
    async def test_key_override_without_sender_keeps_a_senders_batch_whole_after_the_key_frees(self):
        """A sender batched beside another sender's batch keeps adding to that batch after the
        other one flushes, instead of starting a second batch for the same burst."""
        adapter = _make_matrix_adapter()
        adapter._text_batch_key = lambda event: "shared-slot"

        adapter._enqueue_text_event(_thread_event("alice text", "@alice:matrix.org"))
        adapter._enqueue_text_event(_thread_event("bob part one", "@bob:matrix.org"))
        await adapter._flush_text_batch_now("shared-slot")
        adapter._enqueue_text_event(_thread_event("bob part two", "@bob:matrix.org"))

        assert [(e.source.user_id, e.text) for e in adapter._pending_text_batches.values()] == [
            ("@bob:matrix.org", "bob part one\nbob part two")]
        assert await _dispatched_after_flush(adapter) == [
            ("@alice:matrix.org", "alice text"), ("@bob:matrix.org", "bob part one\nbob part two")]

    @pytest.mark.asyncio
    async def test_key_override_never_joins_another_senders_batch_under_a_matching_key(self):
        """A key that spells another slot's alternate still never merges two senders' text."""
        adapter = _make_matrix_adapter()
        adapter._text_batch_key = lambda event: (
            "k:from:@bob:matrix.org" if event.source.user_id == "@carol:matrix.org" else "k")

        adapter._enqueue_text_event(_thread_event("alice text", "@alice:matrix.org"))
        adapter._enqueue_text_event(_thread_event("carol text", "@carol:matrix.org"))
        adapter._enqueue_text_event(_thread_event("bob text", "@bob:matrix.org"))

        assert await _dispatched_after_flush(adapter) == [
            ("@alice:matrix.org", "alice text"), ("@bob:matrix.org", "bob text"), ("@carol:matrix.org", "carol text")]

    @pytest.mark.asyncio
    async def test_same_sender_in_distinct_adapter_lanes_dispatches_separately(self):
        adapter = _make_matrix_adapter()
        adapter._text_batch_key = lambda event: event.source.thread_id
        for lane in ("topic:from:alice", "topic"):
            event = _thread_event(lane, "alice")
            event.source.thread_id = lane
            adapter._enqueue_text_event(event)

        assert await _dispatched_after_flush(adapter) == [("alice", "topic"), ("alice", "topic:from:alice")]

    @pytest.mark.asyncio
    async def test_allowlisted_members_turn_never_carries_another_members_text(self, monkeypatch):
        """With only alice allowlisted, each flushed batch goes through the gateway's receive gate:
        alice's batch is admitted holding only her text, and bob's text reaches the gate as his own
        batch and is refused."""
        from gateway.run import GatewayRunner

        for var in ("MATRIX_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@alice:matrix.org")
        runner = object.__new__(GatewayRunner)
        runner.pairing_store = SimpleNamespace(is_approved=lambda *_a, **_kw: False)
        runner._scale_to_zero_note_real_inbound = lambda: None

        async def _no_hook(event, source):
            return event
        runner._hm_pre_gateway_dispatch_hook = _no_hook
        adapter = _make_matrix_adapter()
        gate_decisions = []

        async def _receive(event):
            admitted = await runner._hm_admit_event(event)
            gate_decisions.append((event.source.user_id, event.text, admitted is not None))
        adapter.handle_message = AsyncMock(side_effect=_receive)

        adapter._enqueue_text_event(_thread_event("alice part one", "@alice:matrix.org"))
        adapter._enqueue_text_event(_thread_event("bob text", "@bob:matrix.org"))
        adapter._enqueue_text_event(_thread_event("alice part two", "@alice:matrix.org"))
        await _dispatched_after_flush(adapter)

        assert sorted(gate_decisions) == [
            ("@alice:matrix.org", "alice part one\nalice part two", True),
            ("@bob:matrix.org", "bob text", False)]


async def _dispatched_after_flush(adapter) -> list:
    """Wait until every pending batch flushed; return the dispatched (sender, text) pairs, sorted."""
    await async_wait_until(lambda: not adapter._pending_text_batches and not adapter._pending_text_batch_tasks,
                           what="text batches flushed")
    return sorted((call.args[0].source.user_id, call.args[0].text) for call in adapter.handle_message.call_args_list)


def _thread_event(text: str, user_id: str) -> MessageEvent:
    """A text event in one shared Matrix thread (``thread_sessions_per_user`` off, the default)."""
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=SessionSource(
        platform=Platform.MATRIX, chat_id="!room:matrix.org", chat_type="group",
        thread_id="$thread:matrix.org", user_id=user_id))


# =====================================================================
# Busy-session text merge keeps the latest message id as the reply anchor
# =====================================================================

@pytest.mark.usefixtures("whatsapp_text_batch_policy")
class TestMergePendingMessageEventLatestIdentity:
    def test_text_merge_carries_latest_message_id_and_reply_anchor(self):
        """The outbound reply advances while the first quote stays intact."""
        from gateway.platforms.base import build_session_key

        first = _make_event("first part", Platform.WHATSAPP, msg_id="wamid.A",
                            reply_to_id="quote.A", reply_to_text="First quote", reply_to_author_id="author-a")
        second = _make_event("second part", Platform.WHATSAPP, msg_id="wamid.B",
                             reply_to_id="quote.B", reply_to_text="Second quote", reply_to_author_id="author-b")
        pending: dict[str, MessageEvent] = {}
        sk = build_session_key(first.source)

        merge_pending_message_event(pending, sk, first, merge_text=True)
        merge_pending_message_event(pending, sk, second, merge_text=True)

        merged = pending[sk]
        assert merged.text == "first part\nsecond part"
        assert merged.message_id == "wamid.B"
        assert merged.reply_context() == ("quote.A", "First quote", "author-a", None, False)
        assert _reply_anchor_for_event(merged) == "wamid.B"

    def test_text_merge_uses_later_quote_without_using_it_as_an_anchor(self):
        """An anchorless follow-up can supply the quote as a complete tuple."""
        from gateway.platforms.base import build_session_key

        first = _make_event("first part", Platform.WHATSAPP, msg_id="wamid.A")
        second = _make_event(
            "second part",
            Platform.WHATSAPP,
            reply_to_id="quote.B",
            reply_to_text="Later quote",
            reply_to_author_id="author-b",
        )
        pending: dict[str, MessageEvent] = {}
        sk = build_session_key(first.source)

        merge_pending_message_event(pending, sk, first, merge_text=True)
        merge_pending_message_event(pending, sk, second, merge_text=True)

        merged = pending[sk]
        assert merged.message_id == "wamid.A"
        assert merged.reply_context() == ("quote.B", "Later quote", "author-b", None, False)
        assert _reply_anchor_for_event(merged) == "wamid.A"

    def test_anchorless_followup_keeps_existing_identity(self):
        first = _make_event("first", Platform.WHATSAPP, msg_id="wamid.A", reply_to_id="wamid.A")
        pending = {"session": first}
        merge_pending_message_event(pending, "session", _make_event("second", Platform.WHATSAPP), merge_text=True)

        assert pending["session"].text == "first\nsecond"
        assert pending["session"].message_id == "wamid.A"
        assert pending["session"].reply_to_message_id == "wamid.A"
        assert _reply_anchor_for_event(pending["session"]) == "wamid.A"


# =====================================================================
# WhatsApp (Baileys bridge) text batching
# =====================================================================

def _make_whatsapp_adapter():
    """Create a minimal WhatsAppAdapter for testing text batching."""
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    config = PlatformConfig(enabled=True, token="test-token")
    adapter = object.__new__(WhatsAppAdapter)
    adapter.platform = Platform.WHATSAPP
    adapter.config = config
    adapter._pending_text_batches = {}
    adapter._pending_text_batch_tasks = {}
    adapter._text_batch_delay_seconds = 0.1
    adapter._text_batch_split_delay_seconds = 0.3
    adapter._active_sessions = {}
    adapter._pending_messages = {}
    adapter._message_handler = AsyncMock()
    adapter.handle_message = AsyncMock()
    return adapter


@pytest.mark.usefixtures("whatsapp_text_batch_policy")
class TestWhatsAppTextBatching:
    @pytest.mark.asyncio
    async def test_single_message_dispatched_after_delay(self):
        adapter = _make_whatsapp_adapter()
        event = _make_event("hello world", Platform.WHATSAPP)

        adapter._enqueue_text_event(event)

        adapter.handle_message.assert_not_called()
        await asyncio.wait_for(
            asyncio.gather(*adapter._pending_text_batch_tasks.values()), timeout=2,
        )

        adapter.handle_message.assert_called_once()
        assert adapter.handle_message.call_args[0][0].text == "hello world"

    @pytest.mark.asyncio
    async def test_split_messages_aggregated_with_latest_message_id(self):
        """A merged batch answers the latest message and keeps quote context."""
        adapter = _make_whatsapp_adapter()

        adapter._enqueue_text_event(
            _make_event("first part", Platform.WHATSAPP, msg_id="wamid.A",
                        reply_to_id="quote.A", reply_to_text="First quote", reply_to_author_id="author-a")
        )
        adapter._enqueue_text_event(
            _make_event("second part", Platform.WHATSAPP, msg_id="wamid.B",
                        reply_to_id="quote.B", reply_to_text="Second quote", reply_to_author_id="author-b")
        )
        adapter._enqueue_text_event(_make_event("third part", Platform.WHATSAPP))

        adapter.handle_message.assert_not_called()
        await asyncio.wait_for(
            asyncio.gather(*adapter._pending_text_batch_tasks.values()), timeout=2,
        )

        adapter.handle_message.assert_called_once()
        dispatched = adapter.handle_message.call_args[0][0]
        assert dispatched.text == "first part\nsecond part\nthird part"
        assert dispatched.message_id == "wamid.B"
        assert dispatched.reply_context() == ("quote.A", "First quote", "author-a", None, False)
        assert _reply_anchor_for_event(dispatched) == "wamid.B"

    @pytest.mark.asyncio
    async def test_rejected_route_keeps_pending_message_and_timer(self):
        adapter = _make_whatsapp_adapter()
        first = _make_event("first", Platform.WHATSAPP, msg_id="wamid.A")
        adapter._enqueue_text_event(first)
        key = adapter._text_batch_key(first)
        original_task = adapter._pending_text_batch_tasks[key]
        rejected = _make_event("rejected", Platform.WHATSAPP, msg_id="wamid.B")
        rejected.source.profile_route_rejected = True

        adapter._enqueue_text_event(rejected)

        assert adapter._pending_text_batches[key] is first
        assert first.text == "first" and first.message_id == "wamid.A"
        assert adapter._pending_text_batch_tasks[key] is original_task
        await asyncio.wait_for(original_task, timeout=2)
        adapter.handle_message.assert_awaited_once_with(first)
        assert _reply_anchor_for_event(first) == "wamid.A"
