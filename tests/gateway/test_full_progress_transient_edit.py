"""A transient edit retains only an idempotent update, never replays the prefix."""
import pytest
from gateway.platforms.base import SendResult
from tests.gateway.test_full_progress_topics import make_turn, enqueue, drain


@pytest.mark.asyncio
async def test_transient_edit_retried_on_completion_without_new_message():
    turn, adapter = make_turn()
    enqueue(turn, {"first": 1})
    state = await drain(turn, adapter)
    adapter.failure = SendResult(success=False, retryable=True, error="temporary")
    enqueue(turn, {"second": 2})
    await drain(turn, adapter, state)
    adapter.failure = None
    await drain(turn, adapter, state)
    assert len(adapter.sent) == 1
    assert '"second": 2' in adapter.posts["1"]


@pytest.mark.asyncio
async def test_skipped_edit_and_reset_retain_unconfirmed_entry():
    from gateway.run_turn_progress_full import reset_after_flush
    turn, adapter = make_turn()
    enqueue(turn, {"first": 1})
    state = await drain(turn, adapter)
    adapter.failure = SendResult(success=True, message_id="1", raw_response={"skipped": True})
    enqueue(turn, {"second": 2})
    await drain(turn, adapter, state)
    assert state.pending_full_edit
    assert not await reset_after_flush(turn, state)
    adapter.failure = None
    await drain(turn, adapter, state)
    assert '"second": 2' in adapter.posts["1"]
    assert len(adapter.sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("later_size", [75, 250], ids=["rollover", "multipart"])
async def test_pending_edit_retains_later_entries_in_order(later_size):
    from gateway.run_turn_progress_full import split_entry

    turn, adapter = make_turn()
    _, first = enqueue(turn, {"first": 1})
    state = await drain(turn, adapter)
    adapter.failure = SendResult(success=False, retryable=True, error="temporary")
    _, second = enqueue(turn, {"second": 2})
    await drain(turn, adapter, state)
    _, later = enqueue(turn, {"later": "x" * later_size})
    assert (len(split_entry(state, later)) > 1) == (later_size == 250)
    assert state._progress_len_fn(turn._progress_text([first, second, later])) > state._PROGRESS_TEXT_LIMIT
    await drain(turn, adapter, state)
    # This entry fits the old bubble, but must not overtake the held entry.
    _, last = enqueue(turn, {"last": 4})
    await drain(turn, adapter, state)
    assert list(adapter.posts.values()) == [first]

    adapter.failure = None
    await drain(turn, adapter, state)

    assert adapter.posts["1"] == first + "\n" + second
    assert "".join(list(adapter.posts.values())[1:]) == later + last
    assert not state.pending_full_edit
    assert turn._ctx.progress_queue.empty()
    assert turn._ctx._cleanup_msg_ids == list(adapter.posts)


@pytest.mark.asyncio
@pytest.mark.parametrize("later_size", [75, 250], ids=["rollover", "multipart"])
async def test_permanent_pending_edit_releases_held_entries(later_size):
    from unittest.mock import AsyncMock

    turn, adapter = make_turn()
    _, first = enqueue(turn, {"first": 1})
    state = await drain(turn, adapter)
    # The update may have landed. Only an edit of this same ID may retry it.
    adapter.failure = SendResult(success=False, retryable=True, raw_response={"delivery_unknown": True})
    _, second = enqueue(turn, {"second": 2})
    _, later = enqueue(turn, {"later": "x" * later_size})
    _, last = enqueue(turn, {"last": 4})
    await drain(turn, adapter, state)
    assert state.pending_full_edit and state.progress_msg_id == "1"
    assert state.full_pending_entries == [later, last]
    assert list(adapter.posts.values()) == [first]

    adapter.failure = None
    adapter.edit_message = AsyncMock(return_value=SendResult(success=False, error="message removed"))
    await drain(turn, adapter, state)

    assert not state.pending_full_edit and not state.full_pending_entries
    adapter.edit_message.assert_awaited_once()
    retry = adapter.edit_message.await_args_list[0].kwargs
    assert (retry["message_id"], retry["content"]) == ("1", first + "\n" + second)
    assert "".join(post["content"] for post in adapter.sent) == first + later + last
    assert state.progress_msg_id == str(len(adapter.sent))
    assert turn._ctx._cleanup_msg_ids == list(adapter.posts)


@pytest.mark.asyncio
@pytest.mark.parametrize("later_size", [75, 250], ids=["rollover", "multipart"])
@pytest.mark.parametrize("complete_while_blocked", [False, True], ids=["running", "completion"])
async def test_sender_preserves_blocked_entry_order(monkeypatch, later_size, complete_while_blocked):
    import asyncio
    from types import SimpleNamespace
    from gateway import run_turn_progress, run_turn_progress_full

    parked, resume, delivered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    never = asyncio.Event()

    async def controlled_sleep(delay):
        if not parked.is_set():
            parked.set()
            await resume.wait()
        else:
            await never.wait()

    proxy = SimpleNamespace(sleep=controlled_sleep, CancelledError=asyncio.CancelledError,
                            create_task=asyncio.create_task, shield=asyncio.shield)
    monkeypatch.setattr(run_turn_progress, "asyncio", proxy)
    monkeypatch.setattr(run_turn_progress_full, "asyncio", proxy)
    turn, adapter = make_turn()
    _, first = enqueue(turn, {"first": 1})
    _, second = enqueue(turn, {"second": 2})
    _, later = enqueue(turn, {"later": "x" * later_size})
    _, last = enqueue(turn, {"last": 4})

    failing = True

    def before_edit():
        if failing:
            adapter.failure = SendResult(success=False, retryable=True, error="temporary")

    def after_send():
        if last in adapter.sent[-1]["content"]:
            delivered.set()

    adapter.after_edit = before_edit
    adapter.after_send = after_send
    sender = asyncio.create_task(turn.send_progress_messages())
    try:
        await asyncio.wait_for(parked.wait(), 2)
        assert list(adapter.posts.values()) == [first]
        failing = False
        adapter.failure = None
        if complete_while_blocked:
            sender.cancel()
        else:
            resume.set()
        await asyncio.wait_for(delivered.wait(), 2)
    finally:
        sender.cancel()
        await asyncio.wait_for(sender, 2)

    assert adapter.posts["1"] == first + "\n" + second
    assert "".join(list(adapter.posts.values())[1:]) == later + last
    assert turn._ctx.progress_queue.empty()
    assert turn._ctx._cleanup_msg_ids == list(adapter.posts)
