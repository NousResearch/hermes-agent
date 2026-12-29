"""A tool line held by the 1.5 s edit throttle still reaches the progress bubble (#172947).

The second of two rapid tool lines waited for a third event: it stayed off screen while a long tool
ran, and was lost when the turn ended during the loop's idle sleep. Drives the real progress loop;
only the platform transport is a fake.
"""

import asyncio
import queue
from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from tests.waiting import async_wait_until


class BubbleAdapter(BasePlatformAdapter):
    """Records the bubble's sends and edits; ``edit_errors`` are raised by the first edits."""

    def __init__(self, edit_errors=()):
        super().__init__(PlatformConfig(enabled=True, token="***"), Platform.DISCORD)
        self.sent, self.edits, self.edit_errors, self.typing = [], [], list(edit_errors), 0

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append(content)
        return SendResult(success=True, message_id=f"m{len(self.sent)}")

    async def edit_message(self, chat_id, message_id, content) -> SendResult:
        if self.edit_errors:
            raise self.edit_errors.pop(0)
        self.edits.append(content)
        return SendResult(success=True, message_id=message_id)

    async def send_typing(self, chat_id, metadata=None) -> None:
        self.typing += 1

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}


async def _open_bubble(adapter, grouping="accumulate"):
    """Start the loop, let its first tool line land and the loop go idle (the typing refresh is the
    last step of a delivery); returns the task, the queue and the agent."""
    agent = SimpleNamespace(is_interrupted=False)
    ctx = TurnContext(
        source=SessionSource(platform=Platform.DISCORD, chat_id="123", chat_type="dm"),
        progress_queue=queue.Queue(), progress_grouping=grouping, tool_progress_enabled=True,
        agent_holder=[agent], _run_still_current=lambda: True)
    runner = SimpleNamespace(_delivery_adapter_for=lambda source: adapter)
    task = asyncio.create_task(TurnRunner(runner, ctx).send_progress_messages())
    ctx.progress_queue.put("first tool")
    await async_wait_until(lambda: adapter.typing, timeout=30)
    return task, ctx.progress_queue, agent


async def _end_turn(task) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("edit_errors", [[], [ConnectionError("reset by peer")]])
async def test_a_throttled_line_is_shown_while_its_tool_still_runs(edit_errors):
    adapter = BubbleAdapter(edit_errors)
    task, progress, _agent = await _open_bubble(adapter)

    progress.put("second tool")  # inside the throttle, and no third event follows
    await async_wait_until(lambda: adapter.edits, timeout=30)
    await _end_turn(task)

    assert adapter.edits == ["first tool\nsecond tool"]  # once: the turn's end repeats nothing
    assert adapter.sent == ["first tool"]


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted, edits", [(False, ["first tool\nsecond tool"]), (True, [])])
async def test_a_line_queued_as_an_idle_turn_ends_is_flushed_unless_interrupted(interrupted, edits):
    adapter = BubbleAdapter()
    task, progress, agent = await _open_bubble(adapter)
    progress.put("second tool")
    agent.is_interrupted = interrupted
    await _end_turn(task)

    assert adapter.edits == edits


@pytest.mark.asyncio
async def test_a_single_tool_turn_ends_without_a_redundant_edit():
    adapter = BubbleAdapter()
    task, _progress, _agent = await _open_bubble(adapter)

    await _end_turn(task)

    assert (adapter.sent, adapter.edits) == (["first tool"], [])


@pytest.mark.asyncio
async def test_one_message_per_tool_sends_every_rapid_line():
    """``tool_progress_grouping: separate`` never edits, so no later batch can carry a throttled line."""
    adapter = BubbleAdapter()
    task, progress, _agent = await _open_bubble(adapter, "separate")

    progress.put("second tool")
    progress.put("third tool")
    await async_wait_until(lambda: len(adapter.sent) == 3, timeout=30)
    await _end_turn(task)

    assert (adapter.sent, adapter.edits) == (["first tool", "second tool", "third tool"], [])


@pytest.mark.asyncio
@pytest.mark.parametrize("line_held, sent", [
    (True, ["first tool", "second tool", "third tool"]),  # the last line waits out the throttle
    (False, ["first tool", "second tool\nthird tool"]),  # both later lines are still unsent
])
async def test_one_message_per_tool_keeps_the_last_lines_when_the_turn_ends_early(line_held, sent):
    adapter = BubbleAdapter()
    task, progress, _agent = await _open_bubble(adapter, "separate")

    progress.put("second tool")
    progress.put("third tool")
    if line_held:
        await async_wait_until(progress.empty, timeout=30)
    await _end_turn(task)

    assert (adapter.sent, adapter.edits) == (sent, [])
