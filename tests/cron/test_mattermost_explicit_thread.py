"""Cron's selected Mattermost thread applies to both text and attached files."""

import asyncio
from concurrent.futures import Future
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cron.scheduler_delivery import _deliver_result
from gateway.config import Platform, PlatformConfig
from plugins.platforms.mattermost.adapter import MattermostAdapter


@pytest.mark.parametrize("target_kind", ["explicit", "origin", "channel-only", "live-reply", "standalone-reply"])
def test_cron_thread_routes_text_and_media_with_replies_off(tmp_path, monkeypatch, target_kind):
    from gateway.platforms import base as platform_base
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(platform_base, "MEDIA_DELIVERY_SAFE_ROOTS", (tmp_path,))
    channel, thread = "c" * 26, "r" * 26
    pconfig = PlatformConfig(enabled=True, token="fixture-token", extra={
        "url": "https://mattermost.example", "reply_mode": "off",
    })
    adapter = MattermostAdapter(pconfig)
    root = "z" * 26 if target_kind.endswith("-reply") else thread
    standalone = target_kind == "standalone-reply"
    selected = {"id": thread, "channel_id": channel, "root_id": root if root != thread else ""}
    adapter._api_get = AsyncMock(side_effect=lambda path: selected if path == f"posts/{thread}" else
                                 {"id": root, "channel_id": channel} if path == f"posts/{root}" else None)
    adapter._session = MagicMock()
    config = MagicMock()
    config.platforms = {Platform.MATTERMOST: pconfig}
    config.get_home_channel.return_value = None
    posts = []

    def post(url, **kwargs):
        response = AsyncMock()
        response.__aenter__.return_value = response
        response.__aexit__.return_value = False
        response.status = 201
        if url.endswith("/files"):
            response.json.return_value = {"file_infos": [{"id": "attachment"}]}
        else:
            assert url.endswith("/posts")
            posts.append(kwargs["json"])
            response.json.return_value = {"id": f"post-{len(posts)}"}
        return response

    adapter._session.post.side_effect = post
    adapter._session.__aenter__.return_value = adapter._session
    lookup = AsyncMock()
    lookup.__aenter__.return_value = lookup
    lookup.status = 200
    lookup.json.return_value = selected
    adapter._session.get.return_value = lookup
    loop = MagicMock()
    loop.is_running.return_value = True

    def run_scheduled(coro, _loop):
        future = Future()
        try:
            future.set_result(asyncio.run(coro))
        except BaseException as exc:  # health: allow BLE001 -- relay the scheduled coroutine outcome
            future.set_exception(exc)
        return future

    job: dict = {"id": "thread-report", "name": "Report", "deliver": f"mattermost:{channel}:{thread}"}
    if target_kind == "origin":
        job.update(deliver="origin", origin={
            "platform": "mattermost", "chat_id": channel, "thread_id": thread,
        })
    elif target_kind == "channel-only":
        job["deliver"] = f"mattermost:{channel}"
    job["attach_to_session"] = True
    attachment = tmp_path / "chart.png"
    attachment.write_bytes(b"image")
    with patch("gateway.config.load_gateway_config", return_value=config), patch(
        "cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}
    ), patch("asyncio.run_coroutine_threadsafe", side_effect=run_scheduled), patch(
        "cron.jobs.update_job"
    ), patch("gateway.outbound.send._live_adapter", return_value=(None, None)), patch(
        "aiohttp.ClientSession", return_value=adapter._session
    ), patch("gateway.mirror.mirror_to_session", return_value=True) as mirror:
        error = _deliver_result(job, f"Report\nMEDIA:{attachment}",
                                adapters={} if standalone else {Platform.MATTERMOST: adapter}, loop=loop)

    assert error is None
    assert len(posts) == (1 if standalone else 2)
    assert posts[0]["message"] == "Report"
    assert posts[-1]["file_ids"] == ["attachment"]
    assert all(post["channel_id"] == channel for post in posts)
    if target_kind == "channel-only":
        assert all("root_id" not in post for post in posts)
    else:
        assert all(post.get("root_id") == root for post in posts)
        mirror.assert_called_once()
        assert mirror.call_args.kwargs["thread_id"] == root