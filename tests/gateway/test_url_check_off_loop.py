"""The URL safety check resolves DNS with a blocking ``getaddrinfo``: no media path may run it on the event loop.

A stalled resolver behind one image link otherwise stops every chat the gateway serves. Each case drives a
real adapter method up to its last check (redirect hops included) and records the thread the check ran on.
"""
import asyncio
import contextlib
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from tests.gateway.test_slack_download_ssrf import SlackAdapter  # installs the slack stubs
from utils import url_safety

URL = "https://files.example/a.png"
SLACK_URL = "https://files.slack.com/files-pri/T1-F1/a.png"


class _RedirectingAiohttp:
    """An aiohttp session whose every GET answers a redirect to another image."""

    def __init__(self, *_args, **_kwargs):
        self.status, self.headers = 302, {"Location": "/next.png"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    def get(self, *_args, **_kwargs):
        return self


class _RedirectingHttpx:
    """The guarded httpx client: every stream answers a redirect, after the response hooks saw it."""

    def __init__(self, **kwargs):
        self.hooks = kwargs["event_hooks"]["response"]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    @contextlib.asynccontextmanager
    async def stream(self, method, url, **_kwargs):
        response = httpx.Response(302, headers={"location": url}, request=httpx.Request(method, url))
        for hook in self.hooks:
            await hook(response)
        yield response


async def _cache_from_url():
    from gateway.platforms.base import cache_image_from_url
    await cache_image_from_url(URL, retries=0)


async def _discord_read():
    from plugins.platforms.discord.adapter import _read_url_image_with_redirect_guard
    await _read_url_image_with_redirect_guard(_RedirectingAiohttp(), URL, timeout=None, request_kwargs={})


async def _discord_document():
    from plugins.platforms.discord.adapter import DiscordAdapter
    adapter = MagicMock(_read_attachment_bytes=AsyncMock(return_value=None))
    await DiscordAdapter._cache_discord_document(adapter, SimpleNamespace(url=URL), ".pdf")


async def _discord_batch():
    from plugins.platforms.discord.adapter_media import DiscordMediaMixin
    adapter = MagicMock(_resolve_channel=AsyncMock())
    await DiscordMediaMixin.send_multiple_images(adapter, "1", [(URL, "")])


async def _discord_url_media():
    from plugins.platforms.discord.adapter_media import DiscordMediaMixin
    await DiscordMediaMixin._send_url_media(
        MagicMock(_resolve_channel=AsyncMock(return_value=None)), "1", URL, None, kind="image",
        filename_for=None, fallback=AsyncMock(), metadata=None, error_metadata=None)


async def _matrix_send():
    from plugins.platforms.matrix.adapter import MatrixAdapter
    adapter = MagicMock(_download_external_media_with_cap=AsyncMock(side_effect=ValueError), emit_media_warning=AsyncMock())
    await MatrixAdapter.send_image(adapter, "!r:x", URL)


async def _matrix_download():
    from plugins.platforms.matrix.adapter import MatrixAdapter
    await MatrixAdapter._download_external_media_with_cap(MagicMock(_proxy_url=None), URL)


async def _mattermost_send():
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    await MattermostAdapter._send_url_as_file(MagicMock(send=AsyncMock()), "c", URL, None, None)


async def _mattermost_batch():
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    await MattermostAdapter._load_batch_image(MagicMock(), URL, 0)


async def _slack_send():
    await SlackAdapter.send_image(MagicMock(), "C1", URL)


async def _slack_download():
    await SlackAdapter._download_slack_file_bytes(MagicMock(), SLACK_URL)


async def _slack_batch():
    from plugins.platforms.slack.adapter_image_batch import collect_image_uploads
    await collect_image_uploads([(URL, "")], str, url_safety.is_safe_url, _RedirectingHttpx, str)


async def _teams_download():
    from plugins.platforms.teams.adapter import TeamsAdapter
    await TeamsAdapter._fetch_attachment_bytes(MagicMock(), URL)


async def _telegram_send():
    from plugins.platforms.telegram.adapter import TelegramAdapter
    await TelegramAdapter.send_image(MagicMock(), "1", URL)


async def _firecrawl_scrape():
    from plugins.web.firecrawl import provider
    await provider._scrape_one(URL, ["markdown"], None)


# (path, checks it makes up to and including the first redirect hop)
@pytest.mark.asyncio
@pytest.mark.parametrize(("drive", "checks"), [
    (_cache_from_url, 2), (_discord_read, 2), (_discord_document, 1), (_discord_batch, 1), (_discord_url_media, 1),
    (_matrix_send, 1), (_matrix_download, 2), (_mattermost_send, 1), (_mattermost_batch, 1), (_slack_send, 2),
    (_slack_download, 3), (_slack_batch, 2), (_teams_download, 2), (_telegram_send, 1), (_firecrawl_scrape, 1),
], ids=lambda value: value.__name__.strip("_") if callable(value) else "")
async def test_url_check_never_runs_on_the_event_loop(drive, checks, monkeypatch):
    from plugins.platforms.discord import adapter as discord_adapter
    from plugins.web.firecrawl import provider as firecrawl_provider
    loop_thread, ran_on = threading.get_ident(), []

    def check(_url):
        ran_on.append(threading.get_ident())
        return True

    for owner in (url_safety, discord_adapter, firecrawl_provider):  # the last two import the name at module top
        monkeypatch.setattr(owner, "is_safe_url", check)
    monkeypatch.setattr(url_safety, "create_ssrf_safe_async_client", _RedirectingHttpx)
    monkeypatch.setattr("aiohttp.ClientSession", _RedirectingAiohttp)
    monkeypatch.setattr(firecrawl_provider, "check_website_access", lambda _url: None)
    monkeypatch.setattr(firecrawl_provider, "_get_firecrawl_client",
                        lambda _capability: SimpleNamespace(scrape=lambda **_kwargs: {"markdown": "x", "metadata": {}}))
    with contextlib.suppress(Exception):  # every download ends in a refusal; only the checks matter here
        await asyncio.wait_for(drive(), 30)
    assert len(ran_on) >= checks
    assert loop_thread not in ran_on


def _telegram():
    from gateway.config import PlatformConfig
    from plugins.platforms.telegram.adapter import TelegramAdapter
    return TelegramAdapter(PlatformConfig(enabled=True, token="tok-TEST")), "_bot"


def _discord():
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter
    return DiscordAdapter(PlatformConfig(enabled=True, token="tok-TEST")), "_client"


@pytest.mark.asyncio
@pytest.mark.parametrize("make", [_telegram, _discord])
@pytest.mark.parametrize("connected_at_start", [True, False])
@pytest.mark.parametrize("safe", [True, False])
async def test_a_disconnect_around_the_url_check_reports_not_connected(monkeypatch, make, connected_at_start, safe):
    """The check yields to the loop, so a disconnect can land in it: no download, and no URL sent as text."""
    adapter, connection = make()
    setattr(adapter, connection, MagicMock() if connected_at_start else None)
    adapter.send = AsyncMock()
    downloads = []

    def check(_url):
        setattr(adapter, connection, None)  # what disconnect() leaves behind
        return safe

    monkeypatch.setattr(url_safety, "is_safe_url", check)
    monkeypatch.setattr("plugins.platforms.discord.adapter.is_safe_url", check)
    monkeypatch.setattr(url_safety, "create_ssrf_safe_async_client", lambda **_kw: downloads.append(1))
    result = await adapter.send_image("1", URL)
    assert (result.success, result.error, downloads) == (False, "Not connected", [])
    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("safe", [True, False])
async def test_mattermost_disconnect_during_the_url_check_reports_not_connected(monkeypatch, safe):
    """``disconnect()`` closes the aiohttp session, which then raises ``RuntimeError`` on any request."""
    import aiohttp
    from gateway.config import PlatformConfig
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="tok-TEST", extra={"url": "https://mm.example"}))
    adapter._session = aiohttp.ClientSession()
    loop = asyncio.get_running_loop()

    def check(_url):
        asyncio.run_coroutine_threadsafe(adapter.disconnect(), loop).result(10)
        return safe

    monkeypatch.setattr(url_safety, "is_safe_url", check)
    result = await adapter.send_image("c", URL)
    assert (result.success, result.error, result.link_fallback) == (False, "Not connected", False)
