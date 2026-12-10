"""Per-sender text batching for the SimpleX adapter.

SimpleX batches a participant's rapid client-side message splits into one
event before dispatch (mirroring Telegram/WhatsApp/Matrix). The batch key
must isolate senders: in a SimpleX *group* ``chat_id`` is the group id while
``source.user_id`` is the member id, so a chat-only key would fuse two
members posting inside the batch window into a single event under the first
sender's identity — dropping the second member's authorship and letting their
text ride the first sender through downstream authorization.

The base adapter's key carries the sender; SimpleX keys on its own ``platform:chat_id``,
so its override appends the sender the same way.
"""

from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import MessageEvent, MessageType, SessionSource
from tests.waiting import async_wait_until


def _make_simplex_adapter():
    """Minimal SimplexAdapter wired only for the text-batching path.

    Built with ``object.__new__`` so no daemon/WebSocket state is required —
    the batching helpers only touch the two pending dicts, the flush delay,
    and ``handle_message`` (mirrors ``_make_matrix_adapter`` in
    ``test_text_batching.py``).
    """
    from plugins.platforms.simplex.adapter import SimplexAdapter

    adapter = object.__new__(SimplexAdapter)
    adapter._platform = adapter.platform = Platform("simplex")
    adapter.config = PlatformConfig(enabled=True)
    adapter._pending_text_batches = {}
    adapter._pending_text_batch_tasks = {}
    adapter._text_batch_delay_seconds = 0.1
    adapter._text_batch_split_delay_seconds = 0.3
    adapter.handle_message = AsyncMock()
    return adapter


def _group_event(text: str, user_id: str) -> MessageEvent:
    """A text event in one shared SimpleX group from a given member."""
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(
            platform=Platform("simplex"),
            chat_id="#team-group",
            chat_type="group",
            user_id=user_id,
        ),
    )


async def _flushed(adapter) -> None:
    await async_wait_until(lambda: not adapter._pending_text_batches and not adapter._pending_text_batch_tasks,
                           what="text batches flushed")


@pytest.mark.asyncio
async def test_different_senders_in_group_not_merged():
    """Two members of one group must not batch together under one identity."""
    adapter = _make_simplex_adapter()

    adapter._enqueue_text_event(_group_event("hi from alice", "alice-member-id"))
    adapter._enqueue_text_event(_group_event("hi from bob", "bob-member-id"))

    await _flushed(adapter)

    # Each sender is dispatched as its own event — never fused into one.
    assert adapter.handle_message.call_count == 2
    dispatched = {
        call.args[0].source.user_id: call.args[0].text
        for call in adapter.handle_message.call_args_list
    }
    assert dispatched == {
        "alice-member-id": "hi from alice",
        "bob-member-id": "hi from bob",
    }
    # No single dispatched event carries both senders' text.
    for text in dispatched.values():
        assert not ("alice" in text and "bob" in text)


@pytest.mark.asyncio
async def test_same_sender_split_chunks_still_batch():
    """One member's split chunks in a group still aggregate into one event."""
    adapter = _make_simplex_adapter()

    adapter._enqueue_text_event(_group_event("first part", "alice-member-id"))
    adapter._enqueue_text_event(_group_event("second part", "alice-member-id"))

    await _flushed(adapter)

    adapter.handle_message.assert_called_once()
    event = adapter.handle_message.call_args[0][0]
    assert "first part" in event.text
    assert "second part" in event.text
    assert event.source.user_id == "alice-member-id"


@pytest.mark.asyncio
async def test_flushing_one_members_batch_leaves_the_other_pending():
    """Taking one member's batch by its key takes that member's text only; the other member's batch
    keeps waiting (``/mute`` flushes every batch in the chat: test_chat_mute.py)."""
    adapter = _make_simplex_adapter()
    alice, bob = _group_event("hi from alice", "alice-member-id"), _group_event("hi from bob", "bob-member-id")
    adapter._enqueue_text_event(alice)
    adapter._enqueue_text_event(bob)

    await adapter._flush_text_batch_now(adapter._text_batch_key(bob))

    adapter.handle_message.assert_called_once()
    assert adapter.handle_message.call_args[0][0].text == "hi from bob"
    assert [event.text for event in adapter._pending_text_batches.values()] == ["hi from alice"]
    for task in adapter._pending_text_batch_tasks.values():
        task.cancel()
