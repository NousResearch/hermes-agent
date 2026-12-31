"""
Tests for media download retry logic added in PR #2982.

Covers:
- gateway/platforms/base.py:       cache_image_from_url
- gateway/platforms/slack.py:      SlackAdapter._download_slack_file
                                    SlackAdapter._download_slack_file_bytes
- gateway/platforms/mattermost.py: MattermostAdapter._send_url_as_file

All async tests use asyncio.run() directly — pytest-asyncio is not installed
in this environment.
"""

import asyncio
import socket
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import httpx

# ---------------------------------------------------------------------------
# Helpers for building httpx exceptions
# ---------------------------------------------------------------------------

def _make_timeout_error() -> httpx.TimeoutException:
    return httpx.TimeoutException("timed out")


def _make_stream_response(content: bytes = b"\xff\xd8\xff fake media"):
    """Build a mock httpx response suitable for ``client.stream()`` usage.

    Exposes ``raise_for_status``, an empty ``headers`` mapping (no
    Content-Length), and an ``aiter_bytes`` async iterator yielding the body
    in one chunk — matching how ``read_httpx_body_with_limit`` consumes it.
    """
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status = MagicMock()
    resp.headers = {}

    async def _aiter():
        yield content

    resp.aiter_bytes = lambda: _aiter()
    return resp


def _make_stream_client(*, responses=None, side_effect=None):
    """Build a mock httpx client whose ``.stream()`` is an async CM.

    ``responses`` is a list of response objects (or exceptions) returned on
    successive ``.stream()`` calls; ``side_effect`` is a single exception
    raised on every call. The returned client also supports being used as an
    ``async with`` context manager (``httpx.AsyncClient(...)``).
    """
    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    call_state = {"i": 0}

    def _stream(method, url, **kwargs):
        idx = call_state["i"]
        call_state["i"] += 1
        if side_effect is not None:
            raise side_effect
        item = responses[idx]
        if isinstance(item, Exception):
            raise item
        cm = AsyncMock()
        cm.__aenter__ = AsyncMock(return_value=item)
        cm.__aexit__ = AsyncMock(return_value=False)
        return cm

    mock_client.stream = MagicMock(side_effect=_stream)
    mock_client._call_state = call_state
    return mock_client


# ---------------------------------------------------------------------------
# cache_image_from_bytes (base.py)
# ---------------------------------------------------------------------------


class TestCacheImageFromBytes:
    """Tests for gateway.platforms.base.cache_image_from_bytes"""

    def test_rejects_html_content(self, tmp_path, monkeypatch):
        monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "img")
        from gateway.platforms.base import cache_image_from_bytes
        with pytest.raises(ValueError, match="non-image data"):
            cache_image_from_bytes(b"<!DOCTYPE html><html><title>Slack</title></html>", ".png")

    @pytest.mark.parametrize("brand,ext", [(b"heic", ".heic"), (b"mif1", ".heif"), (b"avif", ".avif")])
    def test_caches_isobmff_stills(self, tmp_path, monkeypatch, brand, ext):
        """iPhone photos sent as files are HEIC; image_routing transcodes them for vision."""
        monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "img")
        from gateway.platforms.base import cache_image_from_bytes
        data = b"\x00\x00\x00\x18ftyp" + brand + b"\x00\x00\x00\x00mif1heic" + b"\x00" * 64
        path = cache_image_from_bytes(data, ext)
        assert path.endswith(ext)

    def test_rejects_isobmff_video(self, tmp_path, monkeypatch):
        """An MP4 shares the ftyp container but is not an image."""
        monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "img")
        from gateway.platforms.base import cache_image_from_bytes
        with pytest.raises(ValueError, match="non-image data"):
            cache_image_from_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64, ".heic")


# ---------------------------------------------------------------------------
# cache_image_from_url (base.py)
# ---------------------------------------------------------------------------

@patch("utils.url_safety.is_safe_url", return_value=True)
class TestCacheImageFromUrl:
    """Tests for gateway.platforms.base.cache_image_from_url"""


    def test_retries_on_timeout_then_succeeds(self, _mock_safe, tmp_path, monkeypatch):
        """A timeout on the first attempt is retried; second attempt succeeds."""
        monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "img")

        mock_client = _make_stream_client(
            responses=[_make_timeout_error(), _make_stream_response(b"\xff\xd8\xff image data")]
        )
        mock_sleep = AsyncMock()

        async def run():
            with patch("httpx.AsyncClient", return_value=mock_client), \
                 patch("asyncio.sleep", mock_sleep):
                from gateway.platforms.base import cache_image_from_url
                return await cache_image_from_url(
                    "http://example.com/img.jpg", ext=".jpg", retries=2
                )

        path = asyncio.run(run())
        assert path.endswith(".jpg")
        assert mock_client.stream.call_count == 2
        mock_sleep.assert_called_once()


class TestCacheImageFromUrlConnectGuard:
    def test_blocks_private_dns_answer_at_connect_time(self, tmp_path, monkeypatch):
        """A hostname that rebinds after preflight must not reach TCP connect."""
        monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "img")
        for proxy_var in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ):
            monkeypatch.delenv(proxy_var, raising=False)
        # Clearing the variables above is not enough: httpx resolves environment proxies
        # through ``urllib.request.getproxies``, which on macOS falls back to the System
        # Configuration (``scutil --proxy``) when no proxy env var is set — so on a runner
        # with a system-wide proxy the request would dial the proxy, not the rebinding host.
        monkeypatch.setattr("httpx._utils.getproxies", dict)

        answers = [
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))],
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))],
        ]

        def fake_getaddrinfo(host, port, *args, **kwargs):
            assert host == "rebind.test"
            return answers.pop(0)

        from httpcore._backends.auto import AutoBackend

        async def fail_connect_tcp(
            self,
            host,
            port,
            timeout=None,
            local_address=None,
            socket_options=None,
        ):
            raise AssertionError(f"TCP connect attempted for {host}:{port}")

        monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
        monkeypatch.setattr(AutoBackend, "connect_tcp", fail_connect_tcp)

        async def run():
            from gateway.platforms.base import cache_image_from_url
            await cache_image_from_url("http://rebind.test/image.jpg", ext=".jpg", retries=0)

        with pytest.raises(ValueError, match="during connect"):
            asyncio.run(run())

        assert answers == []


# ---------------------------------------------------------------------------
# cache_audio_from_url (base.py)
# ---------------------------------------------------------------------------

@patch("utils.url_safety.is_safe_url", return_value=True)
class TestCacheAudioFromUrl:
    """Tests for gateway.platforms.base.cache_audio_from_url"""


    def test_retries_on_timeout_then_succeeds(self, _mock_safe, tmp_path, monkeypatch):
        """A timeout on the first attempt is retried; second attempt succeeds."""
        monkeypatch.setattr("gateway.platforms.base.AUDIO_CACHE_DIR", tmp_path / "audio")

        mock_client = _make_stream_client(
            responses=[_make_timeout_error(), _make_stream_response(b"audio data")]
        )
        mock_sleep = AsyncMock()

        async def run():
            with patch("httpx.AsyncClient", return_value=mock_client), \
                 patch("asyncio.sleep", mock_sleep):
                from gateway.platforms.base import cache_audio_from_url
                return await cache_audio_from_url(
                    "http://example.com/voice.ogg", ext=".ogg", retries=2
                )

        path = asyncio.run(run())
        assert path.endswith(".ogg")
        assert mock_client.stream.call_count == 2
        mock_sleep.assert_called_once()


# ---------------------------------------------------------------------------
# SSRF redirect guard tests (base.py)
# ---------------------------------------------------------------------------


class TestSSRFRedirectGuard:
    """cache_image_from_url / cache_audio_from_url must reject redirects
    that land on private/internal hosts (e.g. cloud metadata endpoint)."""

    def _make_redirect_response(self, target_url: str):
        """Build a mock httpx response that looks like a redirect."""
        resp = MagicMock()
        resp.is_redirect = True
        resp.next_request = MagicMock(url=target_url)
        return resp

    def _make_client_capturing_hooks(self):
        """Return (mock_client, captured_kwargs dict) where captured_kwargs
        will contain the kwargs passed to httpx.AsyncClient()."""
        captured = {}
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        def factory(*args, **kwargs):
            captured.update(kwargs)
            return mock_client

        return mock_client, captured, factory

    def test_image_blocks_private_redirect(self, tmp_path, monkeypatch):
        """cache_image_from_url rejects a redirect to a private IP."""
        monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "img")

        redirect_resp = self._make_redirect_response(
            "http://169.254.169.254/latest/meta-data"
        )
        mock_client, captured, factory = self._make_client_capturing_hooks()

        def fake_stream(method, _url, **kwargs):
            async def _aenter(*a):
                # Simulate httpx invoking the response event hooks on the stream.
                for hook in captured["event_hooks"]["response"]:
                    await hook(redirect_resp)
                return redirect_resp
            cm = AsyncMock()
            cm.__aenter__ = AsyncMock(side_effect=_aenter)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm

        mock_client.stream = MagicMock(side_effect=fake_stream)

        def fake_safe(url):
            return url == "https://public.example.com/image.png"

        async def run():
            with patch("utils.url_safety.is_safe_url", side_effect=fake_safe), \
                 patch("httpx.AsyncClient", side_effect=factory):
                from gateway.platforms.base import cache_image_from_url
                await cache_image_from_url(
                    "https://public.example.com/image.png", ext=".png"
                )

        with pytest.raises(ValueError, match="Blocked redirect"):
            asyncio.run(run())


# ---------------------------------------------------------------------------
# Slack mock setup (mirrors existing test_slack.py approach)
# ---------------------------------------------------------------------------

def _ensure_slack_mock():
    if "slack_bolt" in sys.modules and hasattr(sys.modules["slack_bolt"], "__file__"):
        return
    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock
    slack_sdk = MagicMock()
    slack_sdk.web.async_client.AsyncWebClient = MagicMock
    for name, mod in [
        ("slack_bolt", slack_bolt),
        ("slack_bolt.async_app", slack_bolt.async_app),
        ("slack_bolt.adapter", slack_bolt.adapter),
        ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
        ("slack_bolt.adapter.socket_mode.async_handler",
         slack_bolt.adapter.socket_mode.async_handler),
        ("slack_sdk", slack_sdk),
        ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ]:
        sys.modules.setdefault(name, mod)


_ensure_slack_mock()

import plugins.platforms.slack.adapter as _slack_mod
_slack_mod.SLACK_AVAILABLE = True

from plugins.platforms.slack.adapter import SlackAdapter
from gateway.config import PlatformConfig


def _make_slack_adapter():
    config = PlatformConfig(enabled=True, token="***")
    adapter = SlackAdapter(config)
    adapter._app = MagicMock()
    adapter._app.client = AsyncMock()
    adapter._bot_user_id = "U_BOT"
    adapter._running = True
    return adapter


# ---------------------------------------------------------------------------
# SlackAdapter diagnostics helpers
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# SlackAdapter._download_slack_file
# ---------------------------------------------------------------------------

# files.slack.com resolves from a fixture: the SSRF check before each download used to look it up
# on the live resolver.
@pytest.mark.usefixtures("public_dns")
class TestSlackDownloadSlackFile:
    """Tests for SlackAdapter._download_slack_file"""

    def test_success_on_first_attempt(self, tmp_path, monkeypatch):
        """Successful download on first try returns a cached file path."""
        monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "img")
        adapter = _make_slack_adapter()

        fake_response = _make_stream_response(b"\x89PNG\r\n\x1a\n fake png")
        fake_response.headers = {"content-type": "image/png"}

        mock_client = _make_stream_client(responses=[fake_response])

        async def run():
            with patch("httpx.AsyncClient", return_value=mock_client):
                return await adapter._download_slack_file(
                    "https://files.slack.com/files-pri/T1-F1/img.jpg", ext=".jpg"
                )

        path = asyncio.run(run())
        assert path.endswith(".jpg")
        mock_client.stream.assert_called_once()

    def test_rejects_html_response(self, tmp_path, monkeypatch):
        """An HTML sign-in page from Slack is rejected, not cached as image."""
        monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "img")
        adapter = _make_slack_adapter()

        fake_response = _make_stream_response(b"<!DOCTYPE html><html><title>Slack</title></html>")
        fake_response.headers = {"content-type": "text/html; charset=utf-8"}

        mock_client = _make_stream_client(responses=[fake_response])

        async def run():
            with patch("httpx.AsyncClient", return_value=mock_client):
                await adapter._download_slack_file(
                    "https://files.slack.com/files-pri/T1-F1/img.jpg", ext=".jpg"
                )

        with pytest.raises(ValueError, match="HTML instead of media"):
            asyncio.run(run())

        # Verify nothing was cached
        img_dir = tmp_path / "img"
        if img_dir.exists():
            assert list(img_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# SlackAdapter._download_slack_file_bytes
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("public_dns")
class TestSlackDownloadSlackFileBytes:
    """Tests for SlackAdapter._download_slack_file_bytes"""

    def test_success_returns_bytes(self):
        """Successful download returns raw bytes."""
        adapter = _make_slack_adapter()

        fake_response = _make_stream_response(b"raw bytes here")
        fake_response.headers = {"content-type": "application/pdf"}

        mock_client = _make_stream_client(responses=[fake_response])

        async def run():
            with patch("httpx.AsyncClient", return_value=mock_client):
                return await adapter._download_slack_file_bytes(
                    "https://files.slack.com/files-pri/T1-F1/file.bin"
                )

        result = asyncio.run(run())
        assert result == b"raw bytes here"


# ---------------------------------------------------------------------------
# MattermostAdapter._send_url_as_file
# ---------------------------------------------------------------------------

def _make_mm_adapter():
    """Build a minimal MattermostAdapter with mocked internals."""
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    config = PlatformConfig(
        enabled=True, token="mm-token-fake",
        extra={"url": "https://mm.example.com"},
    )
    adapter = MattermostAdapter(config)
    adapter._session = MagicMock()
    adapter._upload_file = AsyncMock(return_value="file-id-123")
    adapter._api_post = AsyncMock(return_value={"id": "post-id-abc"})
    adapter.send = AsyncMock(return_value=MagicMock(success=True))
    return adapter


def _make_aiohttp_resp(status: int, content: bytes = b"file bytes",
                       content_type: str = "image/jpeg"):
    """Build a context-manager mock for an aiohttp response."""
    resp = MagicMock()
    resp.status = status
    resp.content_type = content_type
    resp.read = AsyncMock(return_value=content)
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=False)
    return resp


@patch("utils.url_safety.is_safe_url", return_value=True)
class TestMattermostSendUrlAsFile:
    """Tests for MattermostAdapter._send_url_as_file"""


    def test_retries_on_429_then_succeeds(self, _mock_safe):
        """429 on first attempt is retried; 200 on second attempt succeeds."""
        adapter = _make_mm_adapter()

        resp_429 = _make_aiohttp_resp(429)
        resp_200 = _make_aiohttp_resp(200)
        adapter._session.get = MagicMock(side_effect=[resp_429, resp_200])

        mock_sleep = AsyncMock()

        async def run():
            with patch("asyncio.sleep", mock_sleep):
                return await adapter._send_url_as_file(
                    "C123", "http://cdn.example.com/img.png", None, None
                )

        result = asyncio.run(run())
        assert result.success
        assert adapter._session.get.call_count == 2
        mock_sleep.assert_called_once()


    def test_falls_back_on_client_error(self, _mock_safe):
        """aiohttp.ClientError on every attempt falls back to send() with URL."""
        import aiohttp

        adapter = _make_mm_adapter()

        error_resp = MagicMock()
        error_resp.__aenter__ = AsyncMock(
            side_effect=aiohttp.ClientConnectionError("connection refused")
        )
        error_resp.__aexit__ = AsyncMock(return_value=False)
        adapter._session.get = MagicMock(return_value=error_resp)

        async def run():
            with patch("asyncio.sleep", new_callable=AsyncMock):
                return await adapter._send_url_as_file(
                    "C123", "http://cdn.example.com/img.png", None, None
                )

        asyncio.run(run())

        adapter.send.assert_called_once()
        text_arg = adapter.send.call_args[0][1]
        assert "http://cdn.example.com/img.png" in text_arg

    @pytest.mark.parametrize("outcome", ["status", "connection", "url_in_error", "redirects", "plain_value_error"])
    @pytest.mark.parametrize("batch", [False, True])
    def test_logs_no_query_of_a_presigned_url(self, _mock_safe, caplog, outcome, batch):
        """A presigned link is a credential; the log names host and file only (#5300)."""
        import aiohttp
        from yarl import URL

        url = "https://cdn.example.com/private/bucket/img.png?X-Amz-Signature=presigned-value&sig=v2"
        adapter = _make_mm_adapter()
        request_info = aiohttp.RequestInfo(URL(url), "GET", MagicMock(), URL(url))
        failure = {
            "status": None,
            "connection": aiohttp.ClientConnectionError(f"cannot reach {url}"),
            "url_in_error": aiohttp.InvalidURL(url),  # both a ClientError and a ValueError
            "redirects": aiohttp.TooManyRedirects(request_info, ()),
            "plain_value_error": ValueError(f"not allowed: {url}"),
        }[outcome]
        resp = _make_aiohttp_resp(503)
        if failure is not None:
            resp.__aenter__ = AsyncMock(side_effect=failure)
        adapter._session.get = MagicMock(return_value=resp)

        async def run():
            with patch("asyncio.sleep", new_callable=AsyncMock):
                if batch:
                    return await adapter._load_batch_image(url, 0)
                return await adapter._send_url_as_file("C123", url, None, None)

        with caplog.at_level("DEBUG", logger="plugins.platforms.mattermost.adapter"):
            asyncio.run(run())

        messages = [r.getMessage() for r in caplog.records if r.name == "plugins.platforms.mattermost.adapter"]
        assert messages and all("https://cdn.example.com/.../img.png" in m for m in messages)
        assert not [m for m in messages if "presigned-value" in m or "sig=" in m or "bucket" in m]
        if not batch:  # the chat still gets the working link
            assert url in adapter.send.call_args[0][1]


@pytest.mark.parametrize("batch", [False, True])
def test_mattermost_logs_no_link_when_the_url_check_errors(caplog, batch):
    """The URL check runs before the download and logs too, so no logger may name the link."""
    url = "https://cdn.example.com/private/bucket/img.png?hash=presigned-value"
    adapter = _make_mm_adapter()
    load = adapter._load_batch_image(url, 0) if batch else adapter._send_url_as_file("C123", url, None, None)
    with patch("utils.url_safety._getaddrinfo", side_effect=OSError(24, "Too many open files")), \
            caplog.at_level("DEBUG"):
        asyncio.run(load)

    adapter._session.get.assert_not_called()
    assert "URL safety check error (OSError)" in caplog.text
    assert "presigned-value" not in caplog.text and "bucket" not in caplog.text
    if not batch:  # the chat still gets the working link
        assert url in adapter.send.call_args[0][1]
