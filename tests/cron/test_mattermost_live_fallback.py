"""Mattermost cron delivery keeps a failed live send's receipt, never replays a post that may have
landed through the standalone sender, and still delivers independent attachments."""

import asyncio
from concurrent.futures import Future
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from cron.scheduler_delivery import _deliver_result
from gateway.config import Platform, PlatformConfig
from plugins.platforms.mattermost.adapter import MattermostAdapter


def _run_scheduled(coro, _loop):
    """The gateway-loop hop of the real router coroutine, run to completion in place."""
    future = Future()
    try:
        future.set_result(asyncio.run(coro))
    except BaseException as exc:  # health: allow BLE001 -- relay the coroutine's own outcome to the waiter
        future.set_exception(exc)
    return future


@pytest.mark.parametrize(("failed_post", "rejected"), [
    pytest.param(None, False, id="confirmed"),
    pytest.param(1, False, id="first-post-lost"),
    pytest.param(2, False, id="confirmed-prefix-then-lost"),
    pytest.param(2, True, id="confirmed-prefix-then-rejected"),
    pytest.param(1, True, id="first-post-rejected"),
])
def test_live_receipt_decides_standalone_fallback(tmp_path, monkeypatch, failed_post, rejected):
    from gateway.outbound.send import prepare_send_message_platforms

    root = tmp_path / "media-cache"
    root.mkdir()
    attachment = root / "chart.png"
    attachment.write_bytes(b"chart fixture")
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (root,))
    monkeypatch.setenv("MATTERMOST_URL", "https://mattermost.example")
    monkeypatch.setenv("MATTERMOST_TOKEN", "fixture-token")
    prepare_send_message_platforms()
    pconfig = PlatformConfig(enabled=True, token="fixture-token", extra={
        "url": "https://mattermost.example", "max_post_length": 500, "reply_mode": "off"})
    adapter = MattermostAdapter(pconfig)
    config = MagicMock()
    config.platforms = {Platform.MATTERMOST: pconfig}
    config.get_home_channel.return_value = None
    session = MagicMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    posts, uploads = [], []

    def post(url, **kwargs):
        response = AsyncMock()
        response.__aenter__.return_value = response
        response.__aexit__.return_value = False
        response.status = 201
        if url.endswith("/api/v4/files"):
            uploads.append(url)
            response.json.return_value = {"file_infos": [{"id": "chart-file"}]}
            return response
        posts.append(kwargs["json"])
        response.json.return_value = {"id": f"post-{len(posts)}"}
        if len(posts) == failed_post:
            if rejected:
                response.status, response.text.return_value = 400, "post rejected"
            else:  # the server accepted the post; only its acknowledgement is lost
                response.json.side_effect = TimeoutError()
        return response

    session.post.side_effect = post
    adapter._session = session
    loop = MagicMock()
    loop.is_running.return_value = True
    job = {"id": "mm-cron", "name": "Report", "deliver": "origin",
           "origin": {"platform": "mattermost", "chat_id": "channel"}}
    job["attach_to_session"] = True
    content = "a" * 500 + "b" * 100
    with patch("gateway.config.load_gateway_config", return_value=config), \
            patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}), \
            patch("asyncio.run_coroutine_threadsafe", side_effect=_run_scheduled), \
            patch("cron.jobs.update_job"), \
            patch("cron.scheduler_delivery._maybe_mirror_cron_delivery") as mirror, \
            patch("gateway.outbound.send._live_adapter", return_value=(None, None)), \
            patch.object(aiohttp, "ClientSession", return_value=session) as standalone_session:
        error = _deliver_result(job, f"{content}\nMEDIA:{attachment}",
                                adapters={Platform.MATTERMOST: adapter}, loop=loop)

    assert all(p["props"]["disable_mentions"] and len(p["message"]) <= 500 for p in posts)
    file_posts = [p for p in posts if p.get("file_ids")]
    assert len(uploads) == len(file_posts) == 1, "an independent attachment was dropped or sent twice"
    assert file_posts[0]["file_ids"] == ["chart-file"]
    text_posts = [p["message"] for p in posts if not p.get("file_ids")]
    if failed_post == 1 and rejected:
        # Nothing was accepted: the normal standalone fallback delivers the whole text once.
        standalone_session.assert_called_once()
        assert text_posts == [content[:500], content[:500]] and file_posts[0]["message"] == content[500:]
        assert error is None and not job.get("last_delivery_unverified")
        return
    standalone_session.assert_not_called()
    assert text_posts == [content[:500], content[500:]][:failed_post], "an accepted post was replayed"
    assert file_posts[0]["message"] == "📎 chart.png", "only a filename may accompany the independent attachment"
    if failed_post is None:
        assert error is None and mirror.call_args.kwargs["enabled"] is True
        return
    mirror.assert_not_called()
    assert error is not None, "a failed or unacknowledged send must not report success"
    assert job.get("last_delivery_unverified") == (None if rejected else ["mattermost:channel"])


def test_opaque_failed_receipt_keeps_original_fallback_error():
    from types import SimpleNamespace

    from cron.scheduler_delivery import _live_send_text
    from gateway.delivery import DeliverySendError

    target = MagicMock(job={"id": "cron"}, config=MagicMock(), target_adapters={}, loop=MagicMock(),
                             platform=Platform.MATTERMOST, platform_name="mattermost", chat_id="channel",
                             transport=MagicMock())
    failure = DeliverySendError("declined", retryable=True, result=SimpleNamespace(raw_response="opaque"))
    with patch("asyncio.run_coroutine_threadsafe", side_effect=_run_scheduled), \
            patch("gateway.delivery.DeliveryRouter._deliver_to_platform", side_effect=failure), \
            pytest.raises(DeliverySendError, match="declined"):
        _live_send_text(target, "message", None, {}, target_errors=[], delivery_errors=[], unverified_targets=[])
    assert target.live_retryable is True


@pytest.mark.parametrize(("content_status", "retry_status"), [(400, 201), (400, 400), (503, None), (201, None)])
def test_flat_warning_routes_report_and_independent_attachment(tmp_path, monkeypatch, content_status, retry_status):
    """Only a definitive rejection lets cron recover the content after a separate warning."""
    from gateway.outbound.send import prepare_send_message_platforms

    monkeypatch.setenv("MATTERMOST_URL", "https://mattermost.example")
    monkeypatch.setenv("MATTERMOST_TOKEN", "fixture-token")
    prepare_send_message_platforms()
    pconfig = PlatformConfig(enabled=True, token="fixture-token", extra={
        "url": "https://mattermost.example", "max_post_length": 500, "reply_mode": "thread"})
    adapter = MattermostAdapter(pconfig)
    adapter._api_get = AsyncMock(side_effect=lambda path: {"id": path.split("/")[-1], "channel_id": "channel"})
    adapter.warning_notifications_enabled = MagicMock(return_value=True)
    config = MagicMock()
    config.platforms = {Platform.MATTERMOST: pconfig}
    config.get_home_channel.return_value = None
    attachment = tmp_path / "chart.png"
    attachment.write_bytes(b"chart")
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (tmp_path,))
    adapter._upload_file = AsyncMock(return_value="chart-file")
    posts = []

    def post(url, **kwargs):
        posts.append(kwargs["json"])
        payload = posts[-1]
        if payload.get("root_id") == "root":
            status, body = 400, "Invalid RootId parameter"  # never accepts the deleted thread
        elif payload.get("file_ids"):
            status, body = 201, {"id": "attachment"}
        elif payload["message"].startswith("⚠️"):
            status, body = 201, {"id": "warning"}
        else:
            status = content_status if len(posts) == 3 else retry_status
            body = {"id": "report"} if status == 201 else "invalid message"
        response = AsyncMock()
        response.__aenter__.return_value, response.__aexit__.return_value = response, False
        response.status, response.json.return_value = status, body if isinstance(body, dict) else {}
        response.text.return_value = body if isinstance(body, str) else ""
        return response

    session = MagicMock()
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)
    session.post.side_effect = post
    adapter._session = session
    loop = MagicMock()
    loop.is_running.return_value = True
    job = {"id": "mm-cron", "name": "Report", "deliver": "origin",
           "origin": {"platform": "mattermost", "chat_id": "channel"}}
    content = "c" * 500  # fills one post: the warning goes first, on its own
    # Only ordinary replies can fall back to the channel. Explicit cron targets fail closed.
    receipt = asyncio.run(adapter.send("channel", content, metadata={"thread_id": "root", "notify": True}))
    adapter.send = AsyncMock(return_value=receipt)
    verified = AsyncMock(status=200)
    verified.__aenter__.return_value = verified
    verified.json.return_value = {"id": "warning", "channel_id": "channel"}
    session.get.return_value = verified
    with patch("gateway.config.load_gateway_config", return_value=config), \
            patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}), \
            patch("asyncio.run_coroutine_threadsafe", side_effect=_run_scheduled), \
            patch("cron.jobs.update_job"), \
            patch("cron.scheduler_delivery._seed_live_delivery_sessions"), \
            patch("cron.scheduler_delivery._maybe_mirror_cron_delivery"), \
            patch("gateway.outbound.send._live_adapter", return_value=(None, None)), \
            patch.object(aiohttp, "ClientSession", return_value=session) as standalone_session:
        error = _deliver_result(job, f"{content}\nMEDIA:{attachment}",
                                adapters={Platform.MATTERMOST: adapter}, loop=loop)

    assert [p.get("root_id") for p in posts[:3]] == ["root", None, None]
    assert posts[1]["message"].startswith("⚠️") and posts[2]["message"] == content
    files = [p for p in posts[3:] if p.get("file_ids")]
    retry = [p for p in posts[3:] if not p.get("file_ids")]
    adapter._upload_file.assert_awaited_once()
    assert len(files) == 1 and files[0]["file_ids"] == ["chart-file"]
    assert files[0]["root_id"] == ("report" if content_status == 201 else "warning")
    assert all(p["props"]["disable_mentions"] for p in posts)
    if retry_status:
        standalone_session.assert_called_once()
        assert [(p["root_id"], p["message"]) for p in retry] == [("warning", content)]
    else:
        standalone_session.assert_not_called()
        assert not retry
    assert bool(error) == (content_status == 503 or retry_status == 400)
    assert bool(job.get("last_delivery_unverified")) == (content_status == 503)
    assert "thread_id" not in job["origin"]
