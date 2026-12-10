"""Mattermost delivery regressions: thread anchors, bounded captions, batch receipts, flat fallback."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.mattermost.adapter import MattermostAdapter


def _adapter(**extra):
    return MattermostAdapter(PlatformConfig(extra={"max_post_length": 500, **extra}))


@pytest.mark.asyncio
async def test_thread_root_lookup_timeout_keeps_the_original_reply_anchor():
    adapter = _adapter(reply_mode="thread")
    adapter._api_get = AsyncMock(side_effect=TimeoutError())
    adapter._api_post = AsyncMock(return_value={"id": "posted"})

    result = await adapter.send("channel", "reply content", reply_to="original-post")

    assert result.success
    assert [c.args[1]["root_id"] for c in adapter._api_post.await_args_list] == ["original-post"]


@pytest.mark.asyncio
async def test_long_caption_is_bounded_and_files_ride_on_the_last_post(tmp_path):
    adapter = _adapter(reply_mode="thread")
    adapter._api_get = AsyncMock(return_value={"root_id": "root"})
    adapter._upload_file = AsyncMock(return_value="file-a")
    adapter._api_post = AsyncMock(side_effect=[{"id": "post-1"}, {"id": "post-2"}])
    path = tmp_path / "image.png"
    path.write_bytes(b"image")
    caption = "  @here\n![keep](https://example.com/image)\t" + "x" * 700 + "  "

    result = await adapter.send_image_file("channel", str(path), caption=caption, reply_to="root")

    payloads = [c.args[1] for c in adapter._api_post.await_args_list]
    assert "".join(p["message"] for p in payloads) == caption  # never reformatted or trimmed
    assert all(len(p["message"]) <= 500 and p["root_id"] == "root" and p["props"]["disable_mentions"]
               for p in payloads)
    assert [p.get("file_ids") for p in payloads] == [None, ["file-a"]]
    assert result.success and (*result.continuation_message_ids, result.message_id) == ("post-1", "post-2")


@pytest.mark.asyncio
async def test_later_image_batch_lost_ack_keeps_receipt_without_per_image_replay():
    adapter = _adapter(reply_mode="off")
    adapter._load_batch_image = AsyncMock(return_value=(b"image", "image.png", "image/png"))
    adapter._upload_file = AsyncMock(side_effect=[f"file-{i}" for i in range(6)])
    adapter._api_post = AsyncMock(side_effect=[{"id": "first"}, {"_delivery_uncertain": True}])
    adapter.send_image_file = AsyncMock(side_effect=AssertionError("per-image fallback replayed a batch"))

    result = await adapter.send_multiple_images("channel", [("file:///unused", "caption")] * 6)

    assert [c.args[1]["file_ids"] for c in adapter._api_post.await_args_list] == [
        [f"file-{i}" for i in range(5)], ["file-5"]]
    assert not result.success and result.message_id == "first"
    assert result.raw_response["delivery_uncertain"]


@pytest.mark.asyncio
async def test_suppressed_warning_does_not_block_flat_recovery_of_a_full_post():
    adapter = _adapter(reply_mode="thread")
    adapter.warning_text = MagicMock(return_value=" ")
    adapter._api_post = AsyncMock(side_effect=[{"_post_broken_thread_root": True}, {"id": "flat"}])
    body = "f" * 500

    data = await adapter._post_preserving_thread(
        "channel", {"channel_id": "channel", "root_id": "bad", "message": body}, {"notify": True})

    payloads = [c.args[1] for c in adapter._api_post.await_args_list]
    assert data["id"] == "flat" and payloads[1] == {"channel_id": "channel", "message": body}


@pytest.mark.asyncio
async def test_flat_warning_receipt_survives_rejected_content_through_native_retry():
    """Broken thread root: the separate flat warning lands, then the content post is rejected before
    any slice completes. The warning id is a partial receipt, so the native retry neither resends nor
    falls back to plain text (both repeat delivery), and no content is claimed as delivered."""
    adapter = _adapter(reply_mode="thread")
    adapter._api_get = AsyncMock(return_value={})
    adapter.warning_notifications_enabled = MagicMock(return_value=True)
    replies = [(400, "Invalid RootId parameter"), (201, {"id": "warning"}), (400, "invalid message")]
    posts = []

    def post(url, **kwargs):
        posts.append(kwargs["json"])
        status, body = replies[len(posts) - 1] if len(posts) <= len(replies) else (201, {"id": f"post-{len(posts)}"})
        response = AsyncMock()
        response.__aenter__.return_value, response.__aexit__.return_value = response, False
        response.status, response.json.return_value = status, body if isinstance(body, dict) else {}
        response.text.return_value = body if isinstance(body, str) else ""
        return response

    adapter._session = MagicMock()
    adapter._session.post.side_effect = post
    content = "c" * 500  # fills one post: the warning goes first, on its own

    result = await adapter._send_with_retry("channel", content, reply_to="root", metadata={"notify": True})

    assert [p.get("root_id") for p in posts] == ["root", None, None], "the warning or the content was sent again"
    assert posts[1]["message"].startswith("⚠️") and posts[2]["message"] == content
    assert not result.success and result.message_id == "warning"
    assert result.raw_response["partial_overflow"] and result.raw_response["delivered_chunks"] == 0
    assert result.raw_response["delivered_prefix"] == "", "unattempted content claimed as delivered"


@pytest.mark.asyncio
async def test_lost_flat_warning_does_not_hold_back_rejected_thread_content():
    """Broken thread root: the threaded content is rejected, then the separate flat warning's
    acknowledgement is lost (5xx). The never-posted content still goes out flat, once."""
    adapter = _adapter(reply_mode="thread")
    adapter._api_get = AsyncMock(return_value={})
    adapter.warning_notifications_enabled = MagicMock(return_value=True)
    replies = [(400, "Invalid RootId parameter"), (503, ""), (201, {"id": "flat-content"})]
    posts = []

    def post(url, **kwargs):
        posts.append(kwargs["json"])
        status, body = replies[len(posts) - 1] if len(posts) <= len(replies) else (201, {"id": f"post-{len(posts)}"})
        response = AsyncMock()
        response.__aenter__.return_value, response.__aexit__.return_value = response, False
        response.status, response.json.return_value = status, body if isinstance(body, dict) else {}
        response.text.return_value = body if isinstance(body, str) else ""
        return response

    adapter._session = MagicMock()
    adapter._session.post.side_effect = post
    content = "c" * 500  # fills one post: the warning goes first, on its own

    result = await adapter._send_with_retry("channel", content, reply_to="root", metadata={"notify": True})

    assert [p.get("root_id") for p in posts] == ["root", None, None], "content held back or sent again"
    assert posts[1]["message"].startswith("⚠️") and posts[2]["message"] == content
    assert result.success and result.message_id == "flat-content"
    assert not (result.raw_response or {}).get("delivery_uncertain")
