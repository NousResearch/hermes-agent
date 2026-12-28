"""``tool_progress_grouping: latest``: one message that shows only the current action, never its arguments."""
import asyncio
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

    def __init__(self, edits, message_id="1"):
        self.edits, self.message_id, self.log = edits, message_id, []

    async def send(self, chat_id, content, **_):
        self.log.append(("send", content))
        return SendResult(success=True, message_id=self.message_id)

    async def edit_message(self, chat_id, message_id, content, **_):
        self.log.append(("edit", content))
        return SendResult(success=self.edits, message_id=message_id, error=None if self.edits else "message is gone")

    async def send_native_task_card_progress(self, **_):
        return SendResult(success=False, error="cards are down")

    async def send_typing(self, *_, **__):
        pass


READ, RUN, OTHER = ("read_file", {"path": "/secret/a.py"}), ("terminal", {"command": "rm secret"}), ("my_tool", {"q": "secret"})
TEXT = ("__reset__",)  # the gateway sent the model's text below the progress message
CARDS = [{"type": f"tool.{state}", "tool_call_id": name, "tool_name": name, "preview": "secret"}
         for state, name in (("started", "slow"), ("started", "quick"), ("completed", "quick"), ("completed", "slow"))]


async def _run(monkeypatch, events, *, adapter, cards=False):
    """``events``: (seconds, item): a tool, or a raw queue entry (hint, thinking text, TEXT, a card event)."""
    config = {"display": {"platforms": {"feishu": {"tool_progress_grouping": "latest"}}}}
    loop, events = GatewayTurnProgressMixin(), list(events)
    loop._runner = SimpleNamespace(_delivery_adapter_for=lambda source: adapter)
    clock = SimpleNamespace(now=10.0)
    loop._ctx = SimpleNamespace(
        source=SimpleNamespace(chat_id="c", platform=Platform.DISCORD, thread_id=None), _progress_metadata={},
        _progress_reply_to=None, _cleanup_progress=False, _run_still_current=lambda: clock.now < 40, event_message_id=None,
        progress_grouping=resolve_display_setting(config, "feishu", "tool_progress_grouping"), progress_mode="all",
        agent_holder=[SimpleNamespace(is_interrupted=False)], stream_consumer_holder=[None], last_was_terminal_block=[False],
        progress_queue=queue.Queue(), last_progress_msg=[None], repeat_count=[0], _native_slack_task_cards=cards)

    async def sleep(delay):
        clock.now += max(delay, 0.1)
        while events and clock.now - 10 >= events[0][0]:
            item = events.pop(0)[1]
            if item in (READ, RUN, OTHER):
                loop._progress_emit(loop._progress_build_message(item[0], "secret", item[1]))
            else:
                if item == TEXT:
                    adapter.log.append(("text", ""))
                loop._ctx.progress_queue.put(item)

    monkeypatch.setattr(run_turn_progress, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(run_turn_progress, "asyncio", SimpleNamespace(sleep=sleep, CancelledError=asyncio.CancelledError))
    await loop.send_progress_messages()
    assert not events and "secret" not in str(adapter.log)
    return adapter.log


@pytest.mark.asyncio
async def test_one_message_shows_only_the_current_action(monkeypatch):
    log = await _run(monkeypatch, [(1, READ), (4, READ), (7, RUN), (10, OTHER)], adapter=_Adapter(True))
    assert [kind for kind, _ in log] == ["send", "edit", "edit"]  # the second read changes nothing on screen
    assert "Reading" in log[0][1] and "my_tool" in log[2][1] and "\n" not in str([text for _, text in log])
    # Hints and thinking text are not actions: they stay, also when a tool follows at once.
    log = await _run(monkeypatch, [(1, READ), (4, "a hint"), (4, RUN), (9, OTHER)], adapter=_Adapter(True))
    shown = [text.split("\n") for _, text in log[1:]]
    assert [lines.index("a hint") for lines in shown] == [0, 0] and [len(lines) for lines in shown] == [2, 2]
    assert "Running" in shown[0][1] and "my_tool" in shown[1][1]
    # An action (or the hint) still held back when text arrives goes below that text.
    for before in ([(1, READ), (1.4, RUN)], [(1, READ), (1.4, "a hint"), (1.4, RUN)]):
        log = await _run(monkeypatch, [*before, (1.5, TEXT)], adapter=_Adapter(True))
        assert [kind for kind, _ in log] == ["send", "text", "send"] and "Running" in log[2][1]
        assert ("a hint" in log[2][1]) is (len(before) == 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("edits, message_id", [(False, "1"), (True, None)])
async def test_a_refused_edit_does_not_turn_into_a_message_per_tool(monkeypatch, edits, message_id):
    """Nor does a platform that names no message to edit (a Slack slash reply). Other text still arrives, once."""
    log = await _run(monkeypatch, [(1, READ), (4, RUN), (7, "a hint"), (7, OTHER), (12, "a thought"), (15, READ)],
                     adapter=_Adapter(edits, message_id))
    assert [text for kind, text in log if kind == "send"][1:] == ["a hint", "a thought"]
    # Slack's text fallback for its task cards: one message, naming a running task while there is one.
    log = await _run(monkeypatch, [(1 + 3 * n, card) for n, card in enumerate(CARDS)], cards=True, adapter=_Adapter(edits, message_id))
    assert [kind for kind, _ in log].count("send") == 1
    if message_id:
        assert ["quick" if "quick" in text else "slow" for _, text in log] == ["slow", "quick", "slow", "quick"]
