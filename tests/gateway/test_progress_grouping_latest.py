"""``tool_progress_grouping: latest``: one message that shows only the current action, never its arguments."""
import queue
from types import SimpleNamespace

import pytest

from gateway import run_turn_progress
from gateway.config import Platform
from gateway.display_config import resolve_display_setting
from gateway.platforms.base import SendResult
from gateway.run_turn_progress import GatewayTurnProgressMixin


class _Adapter:
    name, MAX_MESSAGE_LENGTH = "fake", 4000

    def __init__(self, editable):
        self.editable, self.log = editable, []

    def format_tool_preview(self, preview):
        return preview.text

    async def send(self, chat_id, content, **_):
        self.log.append(("send", content))
        return SendResult(success=True, message_id="1")

    async def edit_message(self, chat_id, message_id, content, **_):
        self.log.append(("edit", content))
        return SendResult(success=self.editable, message_id=message_id, error=None if self.editable else "message is gone")

    async def send_typing(self, *_, **__):
        pass


async def _run(monkeypatch, *, editable):
    config = {"display": {"platforms": {"feishu": {"tool_progress_grouping": "latest"}}}}
    adapter, loop = _Adapter(editable), GatewayTurnProgressMixin()
    loop._runner = SimpleNamespace(_delivery_adapter_for=lambda source: adapter)
    clock = SimpleNamespace(now=10.0, tools=[
        ("read_file", {"path": "/secret/a.py"}), ("read_file", {"path": "/secret/b.py"}),
        ("terminal", {"command": "rm secret"}), ("my_tool", {"q": "secret"})])
    loop._ctx = SimpleNamespace(
        source=SimpleNamespace(chat_id="c", platform=Platform.DISCORD, thread_id=None), _progress_metadata={},
        _progress_reply_to=None, _cleanup_progress=False, _run_still_current=lambda: clock.now < 40, event_message_id=None,
        progress_grouping=resolve_display_setting(config, "feishu", "tool_progress_grouping"), progress_mode="all",
        agent_holder=[SimpleNamespace(is_interrupted=False)], stream_consumer_holder=[None], last_was_terminal_block=[False],
        progress_queue=queue.Queue(), last_progress_msg=[None], repeat_count=[0], _native_slack_task_cards=False)

    async def sleep(delay):
        clock.now += max(delay, 0.1)
        if clock.tools and clock.now > 12 + 3 * (4 - len(clock.tools)):
            name, args = clock.tools.pop(0)
            loop._progress_emit(loop._progress_build_message(name, "secret", args))

    monkeypatch.setattr(run_turn_progress, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(run_turn_progress, "asyncio", SimpleNamespace(sleep=sleep))
    await loop.send_progress_messages()
    assert not clock.tools
    return adapter.log


@pytest.mark.asyncio
async def test_one_message_shows_only_the_current_action(monkeypatch):
    log = await _run(monkeypatch, editable=True)
    assert [kind for kind, _ in log] == ["send", "edit", "edit"]  # the second read changes nothing on screen
    assert "Reading" in log[0][1] and "my_tool" in log[2][1]
    assert not any("secret" in text or "\n" in text for _, text in log)


@pytest.mark.asyncio
async def test_a_refused_edit_does_not_turn_into_a_message_per_tool(monkeypatch):
    assert [kind for kind, _ in await _run(monkeypatch, editable=False)] == ["send", "edit"]
