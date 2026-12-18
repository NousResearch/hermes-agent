"""``platforms.slack.extra.native_task_cards_scope: dm`` keeps native task cards to 1:1 DMs.

Cards list tool names, file paths and search patterns, and everyone in a channel or group DM
thread sees them. The scope is decided by ``native_task_card_destination_supported`` before any
transport I/O, so an out-of-scope chat takes the gateway's un-cardable-destination path: no tool
progress under Slack's default ``tool_progress: off``, editable text progress when the operator
asked for ``new``/``all``.
"""

import queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult
from gateway.run_turn_runner import TurnRunner
from plugins.platforms.slack.adapter import SlackAdapter


def _adapter(monkeypatch, scope):
    extra = {"native_task_cards": True}
    if scope is not None:
        extra["native_task_cards_scope"] = scope
    adapter = SlackAdapter(PlatformConfig(extra=extra))
    client = SimpleNamespace(api_call=AsyncMock(return_value={"ts": "900.1"}))
    monkeypatch.setattr(adapter, "_get_client", Mock(return_value=client))
    text_reply = SendResult(success=True, message_id="900.2")
    monkeypatch.setattr(adapter, "send", AsyncMock(return_value=text_reply))
    monkeypatch.setattr(adapter, "edit_message", AsyncMock(return_value=text_reply))
    adapter._app = object()
    return adapter, client


async def _run_progress(adapter, chat_id, *, tool_progress_enabled):
    events = queue.Queue()
    for event_type in ("tool.started", "tool.completed"):
        events.put({"type": event_type, "tool_call_id": "call-1",
                    "tool_name": "search_files", "preview": "internal pattern"})
    ctx = SimpleNamespace(
        source=SimpleNamespace(chat_id=chat_id), _progress_reply_to=None,
        _progress_metadata={"thread_id": "100.1"}, _cleanup_progress=False,
        progress_queue=events, tool_progress_enabled=tool_progress_enabled,
        _run_still_current=lambda: not events.empty(), agent_holder=[None],
    )
    await TurnRunner(None, ctx)._send_native_task_card_progress(adapter)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope,chat_id,card", [
    (None, "C1", True),  # unset: cards in every threaded chat, as before the key existed
    ("all", "C1", True),
    ("dm", "D1", True),
    ("dm", "C1", False),
    ("dm", "G1", False),  # a group DM is shared with several people
    (" DM ", "C1", False),
    ("dms", "C1", True),  # unrecognised values keep the default
])
async def test_scope_decides_which_threads_get_cards(monkeypatch, scope, chat_id, card):
    adapter, client = _adapter(monkeypatch, scope)

    await _run_progress(adapter, chat_id, tool_progress_enabled=False)

    methods = [call.args[0] for call in client.api_call.await_args_list]
    if card:
        assert methods[0] == "chat.startStream"
        assert methods[-1] == "chat.stopStream"
    else:
        assert methods == []
        adapter.send.assert_not_awaited()  # Slack's default tool_progress: off stays silent


@pytest.mark.asyncio
async def test_out_of_scope_chat_keeps_the_text_progress_the_operator_asked_for(monkeypatch):
    adapter, client = _adapter(monkeypatch, "dm")

    await _run_progress(adapter, "C1", tool_progress_enabled=True)

    client.api_call.assert_not_awaited()
    adapter.send.assert_awaited_once()
    assert adapter.send.await_args.kwargs["chat_id"] == "C1"
    adapter.edit_message.assert_awaited_once()
