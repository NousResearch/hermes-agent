"""A tool line absorbed while edits are throttled is shown without waiting for another tool."""
import queue
from types import SimpleNamespace

import pytest

from gateway import run_turn_progress
from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.run_turn_progress import GatewayTurnProgressMixin


class _Adapter:
    name, MAX_MESSAGE_LENGTH = "fake", 4000

    def __init__(self):
        self.shown = []

    async def send(self, chat_id, content, **_):
        self.shown.append(content)
        return SendResult(success=True, message_id="1")

    async def edit_message(self, chat_id, message_id, content, **_):
        self.shown.append(content)
        return SendResult(success=True, message_id=message_id)

    async def send_typing(self, *_, **__):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [False, True])
async def test_last_line_of_a_quick_pair_is_shown_while_its_tool_runs(monkeypatch, interrupt):
    adapter, loop = _Adapter(), GatewayTurnProgressMixin()
    loop._runner = SimpleNamespace(_delivery_adapter_for=lambda source: adapter)
    loop._ctx = SimpleNamespace(
        source=SimpleNamespace(chat_id="c", platform=Platform.DISCORD, thread_id=None), _progress_metadata={},
        _progress_reply_to=None, _cleanup_progress=False, _run_still_current=lambda: True, event_message_id=None,
        progress_grouping="accumulate", agent_holder=[SimpleNamespace(is_interrupted=False)],
        progress_queue=queue.Queue(), last_progress_msg=[None], repeat_count=[0], _native_slack_task_cards=False)
    loop._ctx.progress_queue.put("read a.py")
    loop._ctx.progress_queue.put("run tests")
    clock = SimpleNamespace(now=10.0, slept=False, done=False)

    async def sleep(delay):
        clock.now += delay
        if clock.slept:
            clock.done = True  # end the loop after one delivery opportunity
        elif clock.now >= 11.5:
            clock.slept = True
            loop._ctx.agent_holder[0].is_interrupted = interrupt

    loop._ctx._run_still_current = lambda: not clock.done
    monkeypatch.setattr(run_turn_progress, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(run_turn_progress, "asyncio", SimpleNamespace(sleep=sleep))
    await loop.send_progress_messages()
    assert clock.slept
    assert adapter.shown == (["read a.py"] if interrupt else ["read a.py", "read a.py\nrun tests"])
