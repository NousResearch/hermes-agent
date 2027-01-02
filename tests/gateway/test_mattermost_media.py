"""Caption, grouped media and acknowledgement regressions for Mattermost."""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from gateway.config import PlatformConfig

class TestMattermostAuthoritativeFallback:
    def transport(self, outcomes):
        from plugins.platforms.mattermost.adapter import MattermostAdapter
        adapter = MattermostAdapter(PlatformConfig(extra={"max_post_length": 500}))
        adapter._session = MagicMock()
        adapter._api_get = AsyncMock(return_value={"id": "root", "channel_id": "channel", "root_id": "root"})
        adapter._upload_file = AsyncMock(side_effect=[f"file-{i}" for i in range(20)])
        posts, events = [], []

        def post(url, **kwargs):
            import aiohttp
            payload = kwargs["json"]
            posts.append(payload)
            events.append(("post", payload.get("file_ids")))
            response = AsyncMock()
            response.__aenter__.return_value = response
            response.status = 201
            response.text.return_value = "invalid message"
            outcome = outcomes[len(posts) - 1] if len(posts) <= len(outcomes) else "ok"
            response.json.return_value = {"id": f"post-{len(posts)}"}
            if isinstance(outcome, int):
                response.status = outcome
            elif outcome == "empty":
                response.json.return_value = {}
            elif outcome == "invalid":
                response.json.side_effect = ValueError("invalid JSON")
            elif outcome == "invalid_body":
                response.json.return_value = []
            elif outcome == "body_claims_rejection":
                response.json.return_value = {"_post_rejection_status": 413}
            elif outcome == "timeout":
                response.json.side_effect = TimeoutError()
            elif outcome == "disconnect":
                response.json.side_effect = aiohttp.ServerDisconnectedError()
            elif outcome == "cancelled":
                        response.json.side_effect = asyncio.CancelledError()
            elif outcome == "broken_root":
                response.status = 400
                response.text.return_value = "invalid root_id"
            elif outcome == "rejection_body_timeout":
                response.status = 413
                response.text.side_effect = TimeoutError()
            return response

        adapter._session.post.side_effect = post
        return adapter, posts, events

    @pytest.mark.asyncio
    async def test_invalid_thread_stops_single_file_before_upload(self, tmp_path):
        adapter, posts, _ = self.transport([])
        upload = AsyncMock(return_value="file-id")
        adapter._upload_file = upload
        path = tmp_path / "report.pdf"
        path.write_bytes(b"report")
        result = await adapter.send_document(
            "other", str(path), metadata={"thread_id": "root", "explicit_thread": True})
        assert not result.success and result.error and "thread" in result.error.lower()
        upload.assert_not_awaited()
        assert not posts

    @pytest.mark.asyncio
    async def test_batch_requires_an_explicit_file_uri_for_local_images(self, tmp_path):
        adapter, posts, _ = self.transport([])
        path = tmp_path / "local image.png"
        path.write_bytes(b"image")
        assert await adapter._load_batch_image(str(path), 0) is None
        assert await adapter._load_batch_image(path.as_uri(), 0) == (b"image", path.name, "image/png")
        assert not posts

    def images(self, tmp_path, count=2):
        paths = [tmp_path / f"image-{i}.png" for i in range(count)]
        for path in paths:
            path.write_bytes(b"image")
        return [(path.as_uri(), "") for path in paths]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_image", [False, True])
    async def test_refused_link_receipt_does_not_count_as_an_image(self, tmp_path, with_image):
        adapter, posts, _ = self.transport([])
        images = [("https://example.test/unavailable.png", "caption")]
        if with_image:
            images.extend(self.images(tmp_path, 1))
        adapter._load_batch_image = AsyncMock(side_effect=[None, (b"image", "local.png", "image/png")])
        result = await adapter.send_multiple_images("channel", images)
        assert posts[0]["message"] == "caption\nhttps://example.test/unavailable.png"
        assert "file_ids" not in posts[0]
        assert result.link_fallback is (not with_image)
        assert result.success is with_image
        assert result.raw_response["delivered_media"] == int(with_image)
        assert result.raw_response["message_ids"] == (["post-1", "post-2"] if with_image else ["post-1"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_image", [False, True])
    async def test_unacknowledged_link_is_not_safe_to_replay(self, tmp_path, with_image):
        adapter, posts, _ = self.transport([503])
        images = [("https://example.test/unavailable.png", "caption")]
        if with_image:
            images.extend(self.images(tmp_path, 1))
        adapter._load_batch_image = AsyncMock(side_effect=[None, (b"image", "local.png", "image/png")])
        result = await adapter.send_multiple_images("channel", images)
        assert len(posts) == 1 + int(with_image)
        assert not result.success and adapter._send_retry_is_final(result)
        assert result.raw_response["delivered_media"] == int(with_image)
        assert result.raw_response["message_ids"] == (["post-2"] if with_image else [])

    @pytest.mark.parametrize("upload_outcome, fail_at, caption_outcome", [
        (413, 1, "ok"), (503, 2, "ok"), ("missing_id", 1, "ok"),
        ("timeout", 1, "ok"), ("timeout", 7, "ok"),
        (413, 1, "timeout"), (503, 1, "empty"), ("cancelled", 1, "ok"),
    ])
    @pytest.mark.asyncio
    async def test_upload_failure_preserves_only_pending_caption(
        self, tmp_path, upload_outcome, fail_at, caption_outcome,
    ):
        adapter, posts, _events = self.transport(["ok", caption_outcome])
        del adapter._upload_file  # Exercise the real upload helper and local-file reads.
        original_post = adapter._session.post.side_effect
        uploads = []

        def post(url, **kwargs):
            if not url.endswith("/files"):
                return original_post(url, **kwargs)
            uploads.append(kwargs["data"])
            response = AsyncMock()
            response.__aenter__.return_value = response
            response.status = 201
            response.json.return_value = {"file_infos": [{"id": f"file-{len(uploads)}"}]}
            if len(uploads) == fail_at:
                if isinstance(upload_outcome, int):
                    response.status = upload_outcome
                    response.text.return_value = "upload rejected"
                elif upload_outcome == "missing_id":
                    response.json.return_value = {"file_infos": [{}]}
                else:
                    response.__aenter__.side_effect = (
                        asyncio.CancelledError() if upload_outcome == "cancelled" else TimeoutError("upload lost"))
            return response

        adapter._session.post.side_effect = post
        caption = "  explicit @here\n![keep](https://example.com/image)\t" + "x" * 550 + "  "
        delivery = adapter.send_multiple_images(
            "channel", self.images(tmp_path, 8), caption=caption,
            metadata={"thread_id": "root", "mattermost_explicit_thread": True})
        if upload_outcome == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await delivery
            assert len(uploads) == 1 and not posts
            return
        result = await delivery
        assert "".join(p["message"] for p in posts) == caption
        assert len(posts) == 2
        assert len(uploads) == fail_at  # No retry or later media work, including partial current uploads.
        assert all(len(p["message"]) <= 500 and p["root_id"] == "root"
                   and p["props"]["disable_mentions"] for p in posts)
        delivered = 5 if fail_at > 5 else 0
        assert [p.get("file_ids") for p in posts] == [None, [f"file-{i}" for i in range(1, 6)] if delivered else None]
        ids = ["post-1", "post-2"] if caption_outcome == "ok" else ["post-1"]
        assert result.raw_response["message_ids"] == ids
        assert result.message_id == ids[-1]
        assert result.continuation_message_ids == tuple(ids[:-1])
        assert result.success is bool(delivered)
        assert not result.raw_response["success"]
        assert result.raw_response["total_media"] == 8
        assert result.raw_response["delivered_media"] == delivered
        assert result.raw_response["failed_media"] == 8 - delivered
        assert result.raw_response["partial_failure"]
        assert result.error and "upload" in result.error.lower()

    @pytest.mark.parametrize("outcome", ["normal", "all-missing", "upload-failure", "group-rejected"])
    @pytest.mark.asyncio
    async def test_shared_caption_preserves_every_image_caption(self, tmp_path, outcome):
        adapter, posts, __ = self.transport([400, "ok"] if outcome == "group-rejected" else [])
        images = [(path, f"  Chart {index}\t")
                  for index, (path, _) in enumerate(self.images(tmp_path, 6))]
        if outcome == "all-missing":
            images = [(str(tmp_path / f"missing-{index}.png"), label)
                      for index, (_, label) in enumerate(images)]
        elif outcome == "upload-failure":
            adapter._upload_file = AsyncMock(return_value=None)
        result = await adapter.send_multiple_images("channel", images, caption="Quarterly report")

        accepted = posts[1:] if outcome == "group-rejected" else posts
        messages = [post["message"] for post in accepted]
        assert messages[0].startswith("Quarterly report\n  Chart 0\t")
        assert sum(message.count("Quarterly report") for message in messages) == 1
        for _, label in images:
            assert sum(message.count(label) for message in messages) == 1
        assert result.raw_response["delivered_media"] == (
            0 if outcome in {"all-missing", "upload-failure"} else len(images))

    @pytest.mark.parametrize("caption_index", [1, 5])
    @pytest.mark.asyncio
    async def test_upload_rejection_preserves_later_tuple_caption(self, tmp_path, caption_index):
        adapter, posts, _events = self.transport(["ok"])
        del adapter._upload_file
        original_post = adapter._session.post.side_effect
        uploads = []

        def post(url, **kwargs):
            if not url.endswith("/files"):
                return original_post(url, **kwargs)
            uploads.append(kwargs["data"])
            response = AsyncMock()
            response.__aenter__.return_value = response
            response.status = 413
            response.text.return_value = "upload rejected"
            return response

        adapter._session.post.side_effect = post
        adapter._load_batch_image = AsyncMock(wraps=adapter._load_batch_image)
        images = self.images(tmp_path, 1)
        images.extend((str(tmp_path / f"missing-{i}.png"), "") for i in range(1, caption_index + 1))
        images[-1] = (images[-1][0], "B context")
        result = await adapter.send_multiple_images(
            "channel", images, metadata={"thread_id": "root", "mattermost_explicit_thread": True})

        assert [p["message"] for p in posts] == ["B context"]
        assert posts[0]["root_id"] == "root"
        assert posts[0]["props"]["disable_mentions"] is True
        assert not posts[0].get("file_ids")
        assert len(uploads) == 1
        adapter._load_batch_image.assert_awaited_once()
        assert result.raw_response["message_ids"] == ["post-1"]
        assert result.message_id == "post-1"
        assert result.raw_response["delivered_media"] == 0
        assert result.raw_response["failed_media"] == len(images)
        assert result.success is False
        assert result.error and "upload" in result.error.lower()

    @pytest.mark.parametrize("status", [400, 403, 404, 413, 422])
    @pytest.mark.asyncio
    async def test_batch_fallback_requires_authoritative_rejection(self, tmp_path, status):
        adapter, posts, _events = self.transport([status])
        result = await adapter.send_multiple_images(
            "channel", self.images(tmp_path), caption="  caption @here\n",
            metadata={"thread_id": "root", "mattermost_explicit_thread": True})
        assert result.success
        assert result.raw_response["delivered_media"] == 2
        assert result.raw_response["failed_media"] == 0
        assert result.raw_response["message_ids"] == ["post-2", "post-3"]
        assert [p.get("file_ids") for p in posts] == [["file-0", "file-1"], ["file-0"], ["file-1"]]
        assert sum(p["message"] == "  caption @here\n" for p in posts[1:]) == 1
        assert all(p["root_id"] == "root" and p["props"]["disable_mentions"] for p in posts)
        assert adapter._upload_file.await_count == 2

    @pytest.mark.parametrize("outcome", [401, 429, 500, 503, "empty", "timeout", "disconnect",
                                          "invalid", "invalid_body", "body_claims_rejection"])
    @pytest.mark.asyncio
    async def test_batch_never_replays_without_authoritative_rejection(self, tmp_path, outcome):
        adapter, posts, _events = self.transport([outcome])
        adapter._last_post_status = 413
        result = await adapter.send_multiple_images("channel", self.images(tmp_path), caption="caption")
        assert not result.success
        assert result.raw_response["delivered_media"] == 0
        assert result.raw_response["message_ids"] == []
        assert len(posts) == 1

    @pytest.mark.asyncio
    async def test_empty_result_cannot_borrow_stale_rejection(self, tmp_path):
        adapter, _posts, _events = self.transport([])
        adapter._last_post_status = 413
        adapter._api_post = AsyncMock(return_value={})
        result = await adapter.send_multiple_images("channel", self.images(tmp_path), caption="caption")
        assert not result.success
        assert adapter._api_post.await_count == 1

    @pytest.mark.asyncio
    async def test_batch_fallback_waits_before_each_single_file_send(self, tmp_path, monkeypatch):
        adapter, _posts, events = self.transport([413])
        async def delay(seconds):
            events.append(("delay", seconds))
        monkeypatch.setattr("plugins.platforms.mattermost.adapter.asyncio.sleep", delay)
        result = await adapter.send_multiple_images("channel", self.images(tmp_path), human_delay=0.25)
        assert result.success
        assert events == [("post", ["file-0", "file-1"]), ("delay", 0.25),
                          ("post", ["file-0"]), ("delay", 0.25), ("post", ["file-1"])]

    @pytest.mark.parametrize("outcome", [413, "empty", "timeout", "disconnect"])
    @pytest.mark.asyncio
    async def test_fallback_stops_at_first_failed_single_with_prior_receipts(self, tmp_path, outcome):
        adapter, posts, _events = self.transport([413, "ok", outcome])
        result = await adapter.send_multiple_images("channel", self.images(tmp_path, 6), caption="caption")
        assert result.success is (outcome == 413)  # Lost acknowledgements must remain failures.
        assert not result.raw_response["success"]
        assert result.raw_response["delivered_media"] == 1
        assert result.raw_response["failed_media"] == 5
        assert result.raw_response["message_ids"] == ["post-2"]
        assert len(posts) == 3
        assert adapter._upload_file.await_count == 5

    @pytest.mark.parametrize("warning", [False, True])
    @pytest.mark.asyncio
    async def test_acknowledged_caption_or_warning_prevents_single_replay(self, tmp_path, warning):
        adapter, posts, _events = self.transport(["broken_root", "ok", 413] if warning else ["ok", 413])
        adapter._reply_mode = "thread"
        result = await adapter.send_multiple_images(
            "channel", self.images(tmp_path), caption="x" * (500 if warning else 700),
            metadata={"notify": warning, "thread_id": "root", "mattermost_explicit_thread": not warning})
        assert not result.success
        assert result.raw_response["delivered_media"] == 0
        assert result.raw_response["message_ids"] == ["post-2" if warning else "post-1"]
        assert len(posts) == (3 if warning else 2)
        assert all(len(p["message"]) <= 500 for p in posts)

    @pytest.mark.parametrize("single", [413, "timeout"])
    @pytest.mark.asyncio
    async def test_later_batch_caption_depends_on_its_own_ack(self, tmp_path, single):
        adapter, posts, _events = self.transport(["ok", 413, single])
        images = self.images(tmp_path, 7)
        caption = "  sixth image\n"
        images[5] = (images[5][0], caption)
        result = await adapter.send_multiple_images(
            "channel", images, caption="first batch", metadata={"thread_id": "root", "explicit_thread": True})
        receipt = result.raw_response
        assert not receipt["success"] and receipt["delivered_media"] == 5 and receipt["failed_media"] == 2
        assert posts[0]["message"] == "first batch"
        assert all(post["root_id"] == "root" for post in posts)
        assert isinstance(adapter._upload_file, AsyncMock) and adapter._upload_file.await_count == 7
        if single == 413:
            assert len(posts) == 4 and posts[-1]["message"] == caption and "file_ids" not in posts[-1]
            assert receipt["message_ids"] == ["post-1", "post-4"]
        else:
            assert len(posts) == 3 and receipt["delivery_uncertain"]
            assert receipt["message_ids"] == ["post-1"]

    @pytest.mark.parametrize("operation", ["upload", "post"])
    @pytest.mark.asyncio
    async def test_media_exception_details_stay_out_of_logs(self, tmp_path, caplog, operation):
        adapter, _posts, _events = self.transport([])
        failure = RuntimeError("private transport detail")
        if operation == "upload":
            adapter._upload_file = AsyncMock(side_effect=failure)
        else:
            adapter._post_message = AsyncMock(side_effect=failure)
        result = await adapter.send_multiple_images("channel", self.images(tmp_path))
        assert not result.success and not result.raw_response["message_ids"]
        assert str(failure) not in caplog.text

    @pytest.mark.asyncio
    async def test_shared_caption_survives_unposted_single_fallbacks(self, tmp_path):
        adapter, posts, _events = self.transport([413, 413])
        caption = "  explicit @here\n"
        result = await adapter.send_multiple_images("channel", self.images(tmp_path), caption=caption)
        assert not result.success
        assert result.raw_response["delivered_media"] == 0
        assert result.raw_response["message_ids"] == ["post-3"]
        assert len(posts) == 3
        assert posts[-1]["message"] == caption and "file_ids" not in posts[-1]

    @pytest.mark.asyncio
    async def test_shared_caption_lost_ack_remains_uncertain(self, tmp_path):
        adapter, posts, _events = self.transport([413, 413, "timeout"])
        result = await adapter.send_multiple_images("channel", self.images(tmp_path), caption="caption")
        assert not result.success
        assert result.raw_response["delivery"] == "uncertain"
        assert result.raw_response["delivery_uncertain"] is True
        assert result.raw_response["message_ids"] == []
        assert result.raw_response["delivered_media"] == 0
        assert len(posts) == 3

    @pytest.mark.parametrize("all_missing", [False, True])
    @pytest.mark.asyncio
    async def test_tuple_caption_survives_an_entire_missing_batch(self, tmp_path, all_missing):
        adapter, posts, _events = self.transport([])
        images = [(str(tmp_path / f"missing-{i}.png"), "  tuple caption\n" if i == 0 else "") for i in range(5)]
        if not all_missing:
            images += self.images(tmp_path, 1)
        result = await adapter.send_multiple_images("channel", images)
        assert result.success is (not all_missing)
        assert posts[0]["message"] == "  tuple caption\n"
        assert result.raw_response["delivered_media"] == (0 if all_missing else 1)

    @pytest.mark.asyncio
    async def test_fallback_cancellation_propagates_without_another_post(self, tmp_path):
        adapter, posts, _events = self.transport([413, "cancelled"])
        with pytest.raises(asyncio.CancelledError):
            await adapter.send_multiple_images("channel", self.images(tmp_path), caption="caption")
        assert len(posts) == 2
