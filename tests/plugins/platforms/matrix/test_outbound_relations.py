"""Outbound Matrix thread relations at the adapter's transport boundary."""

from itertools import count
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.matrix.adapter import MatrixAdapter


_ROOM = "!room:example.org"
_ANCHOR = "matrix_thread_fallback_event_id"
_ALIAS = "thread_fallback_event_id"
_ROOM_REPLY = object()


@pytest.fixture
def adapter():
    adapter = MatrixAdapter(PlatformConfig(
        enabled=True,
        token="syt_test_token",
        extra={"homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"},
    ))
    adapter._client = SimpleNamespace(
        send_message_event=AsyncMock(side_effect=(f"$sent-{i}" for i in count(1))),
        upload_media=AsyncMock(return_value="mxc://example.org/image"),
    )
    return adapter


def _sent_contents(adapter):
    return [call.args[2] for call in adapter._client.send_message_event.await_args_list]


def _assert_thread_relation(content, fallback, target):
    relation = content["m.relates_to"]
    assert relation["rel_type"] == "m.thread"
    assert relation["event_id"] == "$root"
    assert relation["is_falling_back"] is fallback
    assert relation["m.in_reply_to"] == {"event_id": target}


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply_to", "metadata", "first", "tail"), [
    pytest.param("$root", {"thread_id": "$root"}, (True, "$root"), None, id="gateway-auto-thread"),
    pytest.param(
        "$root", {"thread_id": "$root", _ANCHOR: "$latest"}, (True, "$latest"), None,
        id="gateway-auto-thread-with-anchor",
    ),
    pytest.param(
        "$root", {"thread_id": "$root", _ANCHOR: "$latest"}, (True, "$latest"), (True, "$latest"),
        id="split-root-reply-with-anchor",
    ),
    pytest.param(None, {"thread_id": "$root"}, (True, "$root"), None, id="plain-thread"),
    pytest.param("$reply", {"thread_id": "$root", _ANCHOR: "$latest"}, (False, "$reply"), None, id="genuine"),
    pytest.param("$reply", {"thread_id": "$root"}, (False, "$reply"), (True, "$reply"), id="split"),
    pytest.param(
        "$reply", {"thread_id": "$root", _ANCHOR: "$latest"}, (False, "$reply"), (True, "$latest"),
        id="split-with-anchor",
    ),
    pytest.param(
        None, {"thread_id": "$root", _ANCHOR: " \t", _ALIAS: "$latest"}, (True, "$latest"), None,
        id="blank-anchor-uses-alias",
    ),
    pytest.param(
        None, {"thread_id": "$root", _ANCHOR: " \t", _ALIAS: "  "}, (True, "$root"), None,
        id="blank-anchors-use-root",
    ),
    pytest.param("$reply", {_ANCHOR: "$latest"}, (_ROOM_REPLY, "$reply"), None, id="room-reply"),
])
async def test_text_reply_relation(adapter, reply_to, metadata, first, tail):
    adapter.max_message_length = 60
    text = "one two three four five " * 15 if tail else "Message"

    result = await adapter.send(_ROOM, text, reply_to=reply_to, metadata=metadata)

    assert result.success is True
    head, *tails = _sent_contents(adapter)
    assert bool(tails) is (tail is not None)
    if first[0] is _ROOM_REPLY:
        assert head["m.relates_to"] == {"m.in_reply_to": {"event_id": first[1]}}
    else:
        _assert_thread_relation(head, *first)
    for content in tails:
        _assert_thread_relation(content, *tail)


@pytest.mark.asyncio
@pytest.mark.parametrize(("batch", "reply_to", "anchors", "expected"), [
    pytest.param(False, "$reply", {}, (False, "$reply"), id="genuine-upload"),
    pytest.param(False, None, {_ANCHOR: "$latest", _ALIAS: "$older"}, (True, "$latest"), id="anchored-upload"),
    pytest.param(True, None, {}, (True, "$root"), id="plain-batch"),
    pytest.param(True, None, {_ANCHOR: "$latest"}, (True, "$latest"), id="anchored-batch"),
])
async def test_media_reply_relation(adapter, tmp_path, batch, reply_to, anchors, expected):
    first = tmp_path / "first.png"
    first.write_bytes(b"image")
    metadata = {"thread_id": "$root", **anchors}
    if batch:
        second = tmp_path / "second.png"
        second.write_bytes(b"image")
        result = await adapter.send_multiple_images(
            _ROOM, [(first.as_uri(), "First"), (second.as_uri(), "Second")], metadata=metadata,
        )
    else:
        result = await adapter.send_image_file(_ROOM, str(first), caption="First", reply_to=reply_to, metadata=metadata)

    assert result.success is True
    sent = _sent_contents(adapter)
    assert len(sent) == (2 if batch else 1)
    for event in sent:
        assert event["msgtype"] == "m.image"
        _assert_thread_relation(event, *expected)
