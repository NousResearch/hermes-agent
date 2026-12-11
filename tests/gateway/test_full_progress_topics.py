"""Complete JSON through the existing callback, queue and adapter egress."""
import asyncio
from copy import deepcopy
import json
from queue import Queue
from types import SimpleNamespace

import pytest

from gateway.platforms.base import SendResult
from gateway.run_turn_runner import TurnRunner
from gateway.turn_context import TurnContext
from tests.gateway.test_run_progress_topics import MetadataEditProgressCaptureAdapter


class LiteralCapture(MetadataEditProgressCaptureAdapter):
    MAX_MESSAGE_LENGTH = 180

    def __init__(self):
        super().__init__()
        self.posts = {}
        self.failure = None
        self.after_edit = lambda: None
        self.after_send = lambda: None

    def format_literal_message(self, content):
        return "<pre>" + content.replace("&", "&amp;") + "</pre>"

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append({"content": content, "metadata": metadata, "reply_to": reply_to})
        mid = str(len(self.sent))
        self.posts[mid] = content
        self.after_send()
        return self.failure or SendResult(success=True, message_id=mid)

    async def edit_message(self, chat_id, message_id, content, *, metadata=None, finalize=False):
        self.edits.append({"content": content, "metadata": metadata})
        self.after_edit()
        if self.failure:
            return self.failure
        self.posts[message_id] = content
        return SendResult(success=True, message_id=message_id)


def make_turn(adapter=None, **kwargs):
    adapter = adapter or LiteralCapture()
    ctx = TurnContext(source=SimpleNamespace(chat_id="chat", platform=adapter.platform),
                      _run_still_current=lambda: True, progress_mode="full",
                      tool_progress_enabled=True, progress_queue=Queue(),
                      _progress_metadata={"thread_id": "topic"}, _progress_reply_to="anchor",
                      _cleanup_progress=True, **kwargs)
    return TurnRunner(SimpleNamespace(_delivery_adapter_for=lambda source: adapter), ctx), adapter


def enqueue(turn, args, name="custom"):
    turn.progress_callback("tool.started", name, "short", args)
    return turn._ctx.progress_queue.queue[-1]


async def drain(turn, adapter, state=None):
    state = state or turn._progress_edit_state(adapter)
    await turn._drain_progress_on_cancel(state)
    return state


def test_callback_redacts_complete_args_before_enqueue(monkeypatch):
    monkeypatch.setattr("agent.display.get_tool_preview_max_len", lambda: 4)
    turn, _ = make_turn()
    args = {"text": "complete " * 100, "password": "cedar731"}
    original = deepcopy(args)
    marker, text = enqueue(turn, args)
    assert marker == "__full__"
    assert json.loads(text.split("\n", 1)[1]) == {**args, "password": "***"}
    assert args == original


@pytest.mark.asyncio
@pytest.mark.parametrize("grouping", ["separate", "accumulate"])
async def test_lossless_formatted_limits_threading_and_receipts(grouping):
    turn, adapter = make_turn(progress_grouping=grouping)
    _marker, text = enqueue(turn, {"text": "& 🌲  " * 90})
    await drain(turn, adapter)
    assert "".join(adapter.posts.values()) == text
    assert len(adapter.posts) > 1
    assert all(len(adapter.format_literal_message(p)) <= adapter.MAX_MESSAGE_LENGTH for p in adapter.posts.values())
    assert all(p["metadata"]["_literal_text"] and p["metadata"]["_interim_send"] for p in adapter.sent)
    assert all(p["metadata"]["thread_id"] == "topic" and p["reply_to"] == "anchor" for p in adapter.sent)
    assert turn._ctx._cleanup_msg_ids == list(adapter.posts)


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [False, True])
async def test_no_fresh_send_after_awaited_edit_loses_authority(stale):
    turn, adapter = make_turn()
    enqueue(turn, {"a": 1})
    state = await drain(turn, adapter)
    def revoke():
        if stale:
            turn._ctx._run_still_current = lambda: False
        else:
            turn._ctx.agent_holder = [SimpleNamespace(is_interrupted=True)]
    adapter.after_edit = revoke
    adapter.failure = SendResult(success=False, error="message removed")
    enqueue(turn, {"b": 2})
    await drain(turn, adapter, state)
    assert len(adapter.sent) == 1


@pytest.mark.asyncio
async def test_partial_receipts_stop_without_replay():
    turn, adapter = make_turn()
    adapter.failure = SendResult(success=False, message_id="first", raw_response={"message_ids": ["first", "second"], "partial_delivery": True})
    enqueue(turn, {"text": "wide " * 100})
    await drain(turn, adapter)
    assert len(adapter.sent) == 1
    assert turn._ctx._cleanup_msg_ids == ["first", "second"]


@pytest.mark.asyncio
async def test_interruption_between_chunks_stops_tail():
    turn, adapter = make_turn()
    adapter.after_send = lambda: setattr(turn._ctx, "agent_holder", [SimpleNamespace(is_interrupted=True)])
    enqueue(turn, {"text": "wide " * 100})
    await drain(turn, adapter)
    assert len(adapter.sent) == 1
