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
        self.failure: SendResult | None = None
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


def test_silent_voice_consult_suppresses_full_progress_only_for_its_turn():
    silent, adapter = make_turn(voice_consult_silent=True)
    ordinary, _ = make_turn(adapter)
    silent.progress_callback("tool.started", "custom", "short", {"label": "spoken"})
    _, text = enqueue(ordinary, {"label": "typed"})
    assert silent._ctx.progress_queue.empty()
    assert json.loads(text.split("\n", 1)[1]) == {"label": "typed"}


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
async def test_latest_grouping_keeps_only_the_current_action_with_full_mode():
    turn, adapter = make_turn(progress_grouping="latest")
    enqueue(turn, {"path": "private"}, "read_file")
    enqueue(turn, {"command": "private"}, "terminal")
    delivered = asyncio.Event()
    adapter.after_send = delivered.set
    task = asyncio.create_task(turn.send_progress_messages())
    try:
        await asyncio.wait_for(delivered.wait(), 2)
    finally:
        task.cancel()
        await asyncio.wait_for(task, 2)
    assert len(adapter.posts) == 1
    text = next(iter(adapter.posts.values()))
    assert "Running" in text and "Reading" not in text and "private" not in text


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
async def test_partial_plugin_edit_keeps_receipts_without_posting_the_entry_again():
    turn, adapter = make_turn()
    enqueue(turn, {"a": 1})
    state = await drain(turn, adapter)
    adapter.failure = SendResult(success=False, message_id="3", raw_response={
        "partial_overflow": True, "delivered_message_ids": ["2", "3"], "delivered_prefix": "part",
    })
    enqueue(turn, {"b": 2})
    await drain(turn, adapter, state)
    assert len(adapter.sent) == 1
    assert turn._ctx._cleanup_msg_ids == ["1", "2", "3"]


@pytest.mark.asyncio
async def test_interruption_between_chunks_stops_tail():
    turn, adapter = make_turn()
    adapter.after_send = lambda: setattr(turn._ctx, "agent_holder", [SimpleNamespace(is_interrupted=True)])
    enqueue(turn, {"text": "wide " * 100})
    await drain(turn, adapter)
    assert len(adapter.sent) == 1


@pytest.mark.asyncio
async def test_full_mode_keeps_shared_queue_literal_during_normal_sending():
    turn, adapter = make_turn(_thinking_enabled=True)
    delivered = asyncio.Event()
    adapter.after_send = delivered.set
    turn.progress_callback("_thinking", "_thinking", "still working", {})
    _, entry = enqueue(turn, {"text": "complete"})
    task = asyncio.create_task(turn.send_progress_messages())
    try:
        await asyncio.wait_for(delivered.wait(), 2)
    finally:
        task.cancel()
        await asyncio.wait_for(task, 2)
    assert "still working" in adapter.sent[0]["content"]
    assert adapter.sent[0]["metadata"]["_literal_text"]
    assert adapter.posts["1"].endswith(entry)


def test_hash_in_plain_search_and_local_filename_survives_url_redaction():
    turn, _ = make_turn()
    args = {"query": "C#", "path": "/tmp/work#2.txt", "url": "https://example.test/a#2.txt",
            "link": "relative#access_token=hidden", "password": "hidden",
            "file_path": "//example.test/a#2.txt", "filename": "/tmp/work#opaque", "other": "/a#2.txt"}
    _, entry = enqueue(turn, args)
    assert json.loads(entry.split("\n", 1)[1]) == {
        "query": "C#", "path": "/tmp/work#2.txt", "url": "https://example.test/a#***",
        "link": "relative#***", "password": "***",
        "file_path": "//example.test/a#***", "filename": "/tmp/work#***", "other": "/a#***",
    }


def _google_chat():
    from unittest.mock import MagicMock
    from gateway.config import PlatformConfig
    from tests.gateway.test_google_chat import GoogleChatAdapter

    adapter = GoogleChatAdapter(PlatformConfig(enabled=True))
    adapter._new_authed_http = MagicMock()
    adapter._chat_api = MagicMock()
    messages = adapter._chat_api.spaces.return_value.messages.return_value
    messages.create.return_value.execute.return_value = {"name": "m1"}
    messages.patch.return_value.execute.return_value = {"name": "m1"}
    return adapter, messages


def _google_literal(body):
    text = body["text"]
    assert "<users/" not in text
    assert body["markupSyntax"] == "MARKUP_SYNTAX_CHAT"
    assert text.startswith("```\n") and text.endswith("\n```")
    assert "`" not in text[4:-4]
    return text[4:-4]


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["matrix", "google_chat"])
async def test_formatted_chat_preserves_full_json_on_send_and_edit(platform):
    from unittest.mock import AsyncMock
    from gateway.config import PlatformConfig

    messages = None
    if platform == "matrix":
        from plugins.platforms.matrix.adapter import MatrixAdapter
        adapter = MatrixAdapter(PlatformConfig(enabled=True))
        adapter._send_room_message = AsyncMock(return_value="m1")
        adapter._send_content_event = AsyncMock(return_value=SendResult(success=True, message_id="m1"))
    else:
        adapter, messages = _google_chat()
    turn, _ = make_turn(adapter)
    args = {"content": "![alt](https://example.test/image.png)  **two**   spaces", "password": "hidden"}
    _, first = enqueue(turn, args)
    state = await drain(turn, adapter)
    _, second = enqueue(turn, {"text": "[link](https://example.test/)  done"})
    await drain(turn, adapter, state)
    if messages is None:
        sent = adapter._send_room_message.await_args.args[1]
        edited = adapter._send_content_event.await_args.args[1]["m.new_content"]
        assert "formatted_body" not in sent and "formatted_body" not in edited
        bodies = sent["body"], edited["body"]
    else:
        bodies = tuple(_google_literal(call.call_args.kwargs["body"]) for call in (messages.create, messages.patch))
    assert bodies == (first, first + "\n" + second)
    assert json.loads(bodies[0].split("\n", 1)[1]) == {**args, "password": "***"}


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "patch"])
async def test_google_chat_full_progress_cannot_mention_users(operation):
    adapter, messages = _google_chat()
    turn, _ = make_turn(adapter)
    args = {"<users/all>": [r"\<users/123> ``` <users/all> *bold* \u003c", "🌲"]}
    enqueue(turn, args)
    state = await drain(turn, adapter)
    if operation == "patch":
        enqueue(turn, {"text": "``` <users/all>"})
        await drain(turn, adapter, state)
    body = getattr(messages, operation).call_args.kwargs["body"]
    lines = _google_literal(body).split("\n")
    assert json.loads(lines[1]) == args
    if operation == "patch":
        assert json.loads(lines[3]) == {"text": "``` <users/all>"}


@pytest.mark.asyncio
async def test_google_chat_thinking_preserves_plain_comparisons_and_inline_code():
    adapter, messages = _google_chat()
    turn, _ = make_turn(adapter, _thinking_enabled=True)
    prose = "Check `x < 10` before continuing"
    turn.progress_callback("_thinking", "_thinking", prose, {})
    state = await drain(turn, adapter)
    args = {"text": "``` <users/all>"}
    enqueue(turn, args)
    await drain(turn, adapter, state)
    for api in (messages.create, messages.patch):
        text = api.call_args.kwargs["body"]["text"]
        assert prose in text
        assert text.count("```") == 2 and "<users/" not in text
    assert json.loads(text[4:-4].splitlines()[-1]) == args


@pytest.mark.asyncio
async def test_google_chat_keeps_whole_literal_when_comparison_fits():
    adapter, messages = _google_chat()
    turn, _ = make_turn(adapter)
    state = turn._progress_edit_state(adapter)
    args = {"text": "x" * 80 + "<1"}
    _, text = enqueue(turn, args)
    state._PROGRESS_TEXT_LIMIT = state._progress_len_fn(text)
    await drain(turn, adapter, state)
    [post] = messages.create.call_args_list
    assert json.loads(_google_literal(post.kwargs["body"]).splitlines()[1]) == args


@pytest.mark.asyncio
async def test_google_chat_full_progress_splits_before_transport_after_escaping():
    adapter, messages = _google_chat()
    turn, _ = make_turn(adapter)
    args = {"text": "``` <users/all>  " * 200}
    enqueue(turn, args)
    await drain(turn, adapter)
    bodies = [call.kwargs["body"] for call in messages.create.call_args_list]
    assert len(bodies) > 1
    assert all(len(body["text"]) <= adapter.MAX_MESSAGE_LENGTH for body in bodies)
    entry = "".join(_google_literal(body) for body in bodies)
    assert json.loads(entry.split("\n", 1)[1]) == args


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "patch"])
async def test_google_chat_literal_boundary_keeps_json_and_fences_intact(operation):
    adapter, messages = _google_chat()
    metadata = {"_literal_text": True}

    async def deliver(value):
        if operation == "create":
            return await adapter.send("chat", json.dumps(value), metadata=metadata)
        return await adapter.edit_message("chat", "m1", json.dumps(value), metadata=metadata)

    # Fence and newlines take 8 characters, JSON quotes 2, and the escaped '<' 6.
    value = "<" + "x" * (adapter.MAX_MESSAGE_LENGTH - 16)
    result = await deliver(value)
    assert result.success
    api = getattr(messages, operation)
    body = api.call_args.kwargs["body"]
    assert len(body["text"]) == adapter.MAX_MESSAGE_LENGTH
    assert json.loads(_google_literal(body)) == value
    # The progress controller owns splitting; never truncate or emit an untracked tail.
    overflow = await deliver(value + "x")
    assert not overflow.success
    api.assert_called_once()
