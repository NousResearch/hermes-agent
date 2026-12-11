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
    content = "a" * 500 + "b" * 100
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
    assert error is not None, "a failed or unacknowledged send must not report success"
    assert job.get("last_delivery_unverified") == (None if rejected else ["mattermost:channel"])


def test_flat_warning_receipt_blocks_standalone_replay(monkeypatch):
    """Broken thread root: the separate flat warning lands, then the content post is rejected before
    any content slice completes. That receipt is partial: cron does not replay through the
    standalone sender (which would repeat delivery) and does not report the content delivered."""
    from gateway.outbound.send import prepare_send_message_platforms

    monkeypatch.setenv("MATTERMOST_URL", "https://mattermost.example")
    monkeypatch.setenv("MATTERMOST_TOKEN", "fixture-token")
    prepare_send_message_platforms()
    pconfig = PlatformConfig(enabled=True, token="fixture-token", extra={
        "url": "https://mattermost.example", "max_post_length": 500, "reply_mode": "thread"})
    adapter = MattermostAdapter(pconfig)
    adapter._api_get = AsyncMock(return_value={})
    adapter.warning_notifications_enabled = MagicMock(return_value=True)
    config = MagicMock()
    config.platforms = {Platform.MATTERMOST: pconfig}
    config.get_home_channel.return_value = None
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
    # Capture an ordinary reply receipt: cron thread targets now deliberately fail closed.
    receipt = asyncio.run(adapter.send("channel", content, metadata={"thread_id": "root", "notify": True}))
    adapter.send = AsyncMock(return_value=receipt)
    with patch("gateway.config.load_gateway_config", return_value=config), \
            patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}), \
            patch("asyncio.run_coroutine_threadsafe", side_effect=_run_scheduled), \
            patch("cron.jobs.update_job"), \
            patch("cron.scheduler_delivery._seed_live_delivery_sessions"), \
            patch("cron.scheduler_delivery._maybe_mirror_cron_delivery"), \
            patch("gateway.outbound.send._live_adapter", return_value=(None, None)), \
            patch.object(aiohttp, "ClientSession", return_value=session) as standalone_session:
        error = _deliver_result(job, content, adapters={Platform.MATTERMOST: adapter}, loop=loop)

    standalone_session.assert_not_called()
    assert [p.get("root_id") for p in posts] == ["root", None, None], "the warning or the content was sent again"
    assert posts[1]["message"].startswith("⚠️") and posts[2]["message"] == content
    assert error is not None and "delivered 0 of 1 chunks" in error, "unattempted content reported delivered"
