"""Mattermost proxy handling (#179820): MATTERMOST_PROXY vs env proxies, NO_PROXY, redaction.

Drives the real adapter with recording transport stand-ins; no network is reached.
"""
import asyncio
import logging
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig


def _clear_proxy_env(monkeypatch):
    for name in ("MATTERMOST_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY",
                 "https_proxy", "http_proxy", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)


def _install_fake_aiohttp(monkeypatch, *, fail_with=None, responses=None):
    """Recording stand-ins for aiohttp's session and the SSRF-safe session factory."""
    aiohttp = pytest.importorskip("aiohttp")
    requests, sessions = [], []

    class _Content:
        def iter_chunked(self, _size):
            async def chunks():
                yield b"image-bytes"
            return chunks()

    class _Response:
        content_type = "image/png"

        def __init__(self, status=200, headers=None):
            self.status = status
            self.headers = headers or {}
            self.content = _Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def json(self):
            return {"id": "bot", "username": "hermes", "file_infos": [{"id": "f1"}]}

        async def text(self):
            return ""

    class _WebSocket:
        def __await__(self):
            yield from ()
            return self

        async def send_json(self, _payload):
            return None

        async def close(self):
            return None

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    class _Session:
        def __init__(self, **kwargs):
            self.closed = False
            self.options = kwargs
            sessions.append(self)

        async def close(self):
            self.closed = True

        def _request(self, method, url, **kwargs):
            requests.append((method, url, kwargs.get("proxy")))
            if fail_with is not None:
                raise fail_with
            status, headers = (responses or {}).get(url, (200, {}))
            return _Response(status, headers)

        def get(self, url, **kwargs):
            return self._request("GET", url, **kwargs)

        def post(self, url, **kwargs):
            return self._request("POST", url, **kwargs)

        def put(self, url, **kwargs):
            return self._request("PUT", url, **kwargs)

        def ws_connect(self, url, **kwargs):
            requests.append(("WS", url, kwargs.get("proxy")))
            return _WebSocket()

    monkeypatch.setattr(aiohttp, "ClientSession", _Session)
    monkeypatch.setattr("utils.url_safety.create_ssrf_safe_aiohttp_session", lambda **kw: _Session(**kw))
    return requests, sessions


def _mattermost(url="https://mm.example.com"):
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    return MattermostAdapter(PlatformConfig(enabled=True, token="t", extra={"url": url}))


@pytest.mark.parametrize("proxy", ["http://proxy.example:8080", None])
@pytest.mark.asyncio
async def test_connect_api_and_websocket_requests_honor_mattermost_proxy(monkeypatch, proxy):
    """#179820: MATTERMOST_PROXY alone must route connect()'s users/me, later REST calls, uploads,
    and the WebSocket. Without it no request carries proxy=, so HTTPS_PROXY/trust_env stays in charge."""
    import sys

    _clear_proxy_env(monkeypatch)
    if proxy:
        monkeypatch.setenv("MATTERMOST_PROXY", proxy)
    monkeypatch.setitem(sys.modules, "aiohttp_socks", None)  # HTTP proxy → per-request proxy= kwarg

    requests, sessions = _install_fake_aiohttp(monkeypatch)
    adapter = _mattermost()
    adapter._ws_loop = AsyncMock()  # connect() spawns it; the single session is driven below instead
    try:
        assert await adapter.connect() is True
        await adapter._api_get("channels/c1")
        assert await adapter._upload_file("c1", b"x", "x.png") == "f1"
        await adapter._ws_connect_and_listen()
    finally:
        await adapter.disconnect()

    assert len(sessions) == 2  # the configured-server session and the media session
    urls = {(method, url) for method, url, _proxy in requests}
    assert ("GET", "https://mm.example.com/api/v4/users/me") in urls
    assert ("GET", "https://mm.example.com/api/v4/channels/c1") in urls
    assert ("POST", "https://mm.example.com/api/v4/files") in urls
    assert ("WS", "wss://mm.example.com/api/v4/websocket") in urls
    assert {request_proxy for _method, _url, request_proxy in requests} == {proxy}


@pytest.mark.asyncio
async def test_proxy_connector_disables_trust_env_on_proxied_sessions(monkeypatch):
    """An aiohttp-socks connector must not also let trust_env add HTTPS_PROXY (double-proxying)."""
    import sys
    from types import SimpleNamespace

    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("MATTERMOST_PROXY", "socks5://proxy.example:1080")
    monkeypatch.setenv("HTTPS_PROXY", "http://env-proxy.example:3128")
    monkeypatch.setattr("plugins.platforms.mattermost.adapter.gateway_trust_env", lambda: True)

    class _ProxyConnector:
        @classmethod
        def from_url(cls, _url, **_kw):
            return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "aiohttp_socks", SimpleNamespace(ProxyConnector=_ProxyConnector))
    _requests, _sessions = _install_fake_aiohttp(monkeypatch)
    adapter = _mattermost()
    adapter._ws_loop = AsyncMock()
    try:
        assert await adapter.connect() is True
    finally:
        await adapter.disconnect()

    assert adapter._session.options["trust_env"] is False
    assert adapter._media_session.options["trust_env"] is True  # direct session: env NO_PROXY still applies
    assert adapter._media_proxy_session.options["trust_env"] is False


@pytest.mark.asyncio
async def test_env_proxy_is_left_to_aiohttp_trust_env(monkeypatch):
    """Without MATTERMOST_PROXY, HTTP_PROXY/HTTPS_PROXY stay on trust_env: aiohttp picks the
    scheme-matched proxy for the server and applies NO_PROXY per request natively."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTP_PROXY", "http://http-proxy.example:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://https-proxy.example:8443")
    monkeypatch.setattr("plugins.platforms.mattermost.adapter.gateway_trust_env", lambda: True)
    requests, _sessions = _install_fake_aiohttp(monkeypatch)

    adapter = _mattermost("http://mm.internal")
    adapter._ws_loop = AsyncMock()
    try:
        assert await adapter.connect() is True
    finally:
        await adapter.disconnect()

    assert adapter._proxy_url is None
    assert adapter._session.options["trust_env"] is True
    assert "connector" not in adapter._session.options
    assert {proxy for _m, _url, proxy in requests} == {None}


@pytest.mark.asyncio
async def test_no_proxy_bypasses_env_proxy_for_server_and_linked_media(monkeypatch):
    """HTTPS_PROXY with NO_PROXY covering the server must not proxy users/me, and a bypassed media
    host must be fetched directly too."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://corp-proxy.example:8080")
    monkeypatch.setenv("NO_PROXY", "mm.internal,media.example")
    requests, _sessions = _install_fake_aiohttp(monkeypatch)
    monkeypatch.setattr("utils.url_safety.is_safe_url", lambda _url: True)

    async def _safe(_url):
        return True
    monkeypatch.setattr("utils.url_safety.async_is_safe_url", _safe)

    adapter = _mattermost("https://mm.internal")
    adapter._ws_loop = AsyncMock()
    try:
        assert await adapter.connect() is True
        assert await adapter._load_batch_image("http://media.example/a.png", 0) is not None
        assert await adapter._load_batch_image("http://elsewhere.example/a.png", 0) is not None
    finally:
        await adapter.disconnect()

    assert [proxy for _m, url, proxy in requests if url.endswith("/api/v4/users/me")] == [None]
    assert [proxy for _m, url, proxy in requests if url == "http://media.example/a.png"] == [None]


@pytest.mark.asyncio
async def test_explicit_proxy_honours_no_proxy_per_linked_media_destination(monkeypatch):
    """An explicit MATTERMOST_PROXY is resolved per media URL so NO_PROXY bypasses just that host."""
    import sys

    _clear_proxy_env(monkeypatch)
    monkeypatch.setitem(sys.modules, "aiohttp_socks", None)  # per-request proxy= kwarg, not a connector
    monkeypatch.setenv("MATTERMOST_PROXY", "http://mm-proxy.example:8080")
    monkeypatch.setenv("NO_PROXY", "media.example")
    requests, _sessions = _install_fake_aiohttp(monkeypatch)
    monkeypatch.setattr("utils.url_safety.is_safe_url", lambda _url: True)

    async def _safe(_url):
        return True
    monkeypatch.setattr("utils.url_safety.async_is_safe_url", _safe)

    adapter = _mattermost("https://mm.internal")
    adapter._ws_loop = AsyncMock()
    try:
        assert await adapter.connect() is True
        assert await adapter._load_batch_image("http://media.example/a.png", 0) is not None
        assert await adapter._load_batch_image("http://elsewhere.example/a.png", 0) is not None
    finally:
        await adapter.disconnect()

    assert [proxy for _m, url, proxy in requests if url.endswith("/api/v4/users/me")] == ["http://mm-proxy.example:8080"]
    assert [proxy for _m, url, proxy in requests if url == "http://media.example/a.png"] == [None]
    assert [proxy for _m, url, proxy in requests if url == "http://elsewhere.example/a.png"] == ["http://mm-proxy.example:8080"]


@pytest.mark.asyncio
async def test_proxy_credentials_are_redacted_from_network_failure_logs(monkeypatch, caplog):
    """A failing request through a credential-bearing proxy must not echo the URL into the log."""
    import logging
    import sys

    aiohttp = pytest.importorskip("aiohttp")
    _clear_proxy_env(monkeypatch)
    monkeypatch.setitem(sys.modules, "aiohttp_socks", None)  # per-request proxy= kwarg, not a connector
    password = "MattermostProxySecret"
    proxy = f"http://bob:{password}@proxy.example:8080"
    monkeypatch.setenv("MATTERMOST_PROXY", proxy)
    _requests, _sessions = _install_fake_aiohttp(
        monkeypatch, fail_with=aiohttp.ClientError(f"cannot connect through {proxy}"))

    adapter = _mattermost()
    with caplog.at_level(logging.ERROR, logger="plugins.platforms.mattermost.adapter"):
        assert await adapter.connect() is False

    assert "network error" in caplog.text
    assert " via " in caplog.text  # describe_proxy_error replaced the raw exception text
    assert password not in caplog.text


@pytest.mark.asyncio
async def test_upload_proxy_credentials_are_redacted_from_failure_logs(monkeypatch, caplog):
    """A failed file upload must not log the credential-bearing proxy URL either."""
    import logging
    import sys

    aiohttp = pytest.importorskip("aiohttp")
    _clear_proxy_env(monkeypatch)
    monkeypatch.setitem(sys.modules, "aiohttp_socks", None)
    password = "MattermostUploadSecret"
    proxy = f"http://bob:{password}@proxy.example:8080"
    monkeypatch.setenv("MATTERMOST_PROXY", proxy)
    _requests, _sessions = _install_fake_aiohttp(monkeypatch)

    adapter = _mattermost()
    adapter._ws_loop = AsyncMock()
    original = None
    try:
        assert await adapter.connect() is True

        class _FailingSession:
            def post(self, *_args, **_kwargs):
                raise aiohttp.ClientError(f"cannot upload through {proxy}")

        original = adapter._session
        adapter._session = _FailingSession()
        with caplog.at_level(logging.ERROR, logger="plugins.platforms.mattermost.adapter"):
            assert await adapter._upload_file("c1", b"x", "x.png") is None
    finally:
        if original is not None:
            adapter._session = original
        await adapter.disconnect()

    assert "file upload network error" in caplog.text
    assert " via " in caplog.text
    assert password not in caplog.text


@pytest.mark.asyncio
async def test_connect_closes_the_session_when_media_session_setup_fails(monkeypatch):
    """A media-session constructor failure must not leak the already-open server session."""
    _clear_proxy_env(monkeypatch)
    _requests, sessions = _install_fake_aiohttp(monkeypatch)

    def _boom(**_kwargs):
        raise RuntimeError("media session unavailable")

    monkeypatch.setattr("utils.url_safety.create_ssrf_safe_aiohttp_session", _boom)
    adapter = _mattermost()
    with pytest.raises(RuntimeError):
        await adapter.connect()
    assert len(sessions) == 1 and sessions[0].closed


@pytest.mark.asyncio
async def test_media_redirect_hop_repicks_proxy_route(monkeypatch):
    """A proxied link redirecting to a NO_PROXY host must dial the redirect hop directly."""
    import sys

    _clear_proxy_env(monkeypatch)
    monkeypatch.setitem(sys.modules, "aiohttp_socks", None)
    monkeypatch.setenv("MATTERMOST_PROXY", "http://mm-proxy.example:8080")
    monkeypatch.setenv("NO_PROXY", "bypass.example")
    responses = {
        "http://proxied.example/a.png": (302, {"Location": "http://bypass.example/b.png"}),
        "http://bypass.example/b.png": (200, {}),
    }
    requests, _sessions = _install_fake_aiohttp(monkeypatch, responses=responses)
    monkeypatch.setattr("utils.url_safety.is_safe_url", lambda _url: True)

    async def _safe(_url):
        return True
    monkeypatch.setattr("utils.url_safety.async_is_safe_url", _safe)

    adapter = _mattermost("https://mm.internal")
    adapter._ws_loop = AsyncMock()
    try:
        assert await adapter.connect() is True
        assert await adapter._load_batch_image("http://proxied.example/a.png", 0) is not None
    finally:
        await adapter.disconnect()

    routes = {url: proxy for method, url, proxy in requests if method == "GET"}
    assert routes["http://proxied.example/a.png"] == "http://mm-proxy.example:8080"
    assert routes["http://bypass.example/b.png"] is None


@pytest.mark.asyncio
async def test_batch_upload_failure_falls_back_without_proxy_credentials_in_logs(monkeypatch, caplog):
    """A failed upload in a batch must trigger the per-image fallback, with a redacted log line only."""
    import logging

    aiohttp = pytest.importorskip("aiohttp")
    from gateway.platforms.base import BasePlatformAdapter, SendResult

    _clear_proxy_env(monkeypatch)
    password = "MattermostBatchSecret"
    proxy = f"http://user:{password}@proxy.example:1080"
    adapter = _mattermost("https://mm.internal")
    adapter._redaction_proxy = proxy
    adapter._proxy_request_kwargs = {"proxy": proxy}

    class _FailingSession:
        def post(self, *_args, **_kwargs):
            raise aiohttp.ClientError(f"cannot upload through {proxy}")

    adapter._session = _FailingSession()
    adapter._load_batch_image = AsyncMock(return_value=(b"image", "a.png", "image/png"))
    fallback = AsyncMock(return_value=SendResult(success=True, message_id="fallback"))
    monkeypatch.setattr(BasePlatformAdapter, "send_multiple_images", fallback)

    with caplog.at_level(logging.WARNING, logger="plugins.platforms.mattermost.adapter"):
        result = await adapter.send_multiple_images("c1", [("http://img.example/a.png", "pic")])

    assert result.success is True
    fallback.assert_awaited_once()
    assert password not in caplog.text


def _install_fake_aiohttp_socks(monkeypatch):
    """A fake aiohttp_socks whose connector rejects what python-socks 2.8 rejects."""

    class _ProxyConnector:
        @classmethod
        def from_url(cls, url, **_kwargs):
            if url.lower().startswith(("https://", "socks5h://")):
                raise ValueError(f"invalid proxy scheme: {url}")
            return SimpleNamespace(url=url)

    class _ProxyError(Exception):
        pass

    class _ProxyConnectionError(_ProxyError):
        pass

    class _ProxyTimeoutError(_ProxyError):
        pass

    module = SimpleNamespace(
        ProxyConnector=_ProxyConnector, ProxyError=_ProxyError,
        ProxyConnectionError=_ProxyConnectionError, ProxyTimeoutError=_ProxyTimeoutError)
    monkeypatch.setitem(sys.modules, "aiohttp_socks", module)
    return module


def _failing_session(error):
    class _Session:
        closed = False

        def get(self, *_args, **_kwargs):
            raise error

        def post(self, *_args, **_kwargs):
            raise error

        async def close(self):
            self.closed = True

    return _Session()


@pytest.mark.asyncio
async def test_https_proxy_skips_the_aiohttp_socks_connector(monkeypatch):
    """python-socks rejects https:// proxies; aiohttp's per-request proxy= must be used instead."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("MATTERMOST_PROXY", "https://secure-proxy.example:8443")
    _install_fake_aiohttp_socks(monkeypatch)
    requests, _sessions = _install_fake_aiohttp(monkeypatch)

    adapter = _mattermost()
    adapter._ws_loop = AsyncMock()
    try:
        assert await adapter.connect() is True
    finally:
        await adapter.disconnect()

    assert "connector" not in adapter._session.options
    assert [proxy for _m, url, proxy in requests if url.endswith("/api/v4/users/me")] == [
        "https://secure-proxy.example:8443"]


@pytest.mark.asyncio
async def test_socks5h_proxy_is_normalized_for_aiohttp_socks(monkeypatch):
    """socks5h:// is python-socks' spelling; the connector gets socks5:// (rdns is already forced)."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("MATTERMOST_PROXY", "socks5h://proxy.example:1080")
    _install_fake_aiohttp_socks(monkeypatch)
    _requests, _sessions = _install_fake_aiohttp(monkeypatch)

    adapter = _mattermost()
    adapter._ws_loop = AsyncMock()
    try:
        assert await adapter.connect() is True
    finally:
        await adapter.disconnect()

    assert adapter._session.options["connector"].url == "socks5://proxy.example:1080"


@pytest.mark.asyncio
async def test_socks5h_env_proxy_without_mattermost_proxy_leaves_media_setup_alone(monkeypatch):
    """ALL_PROXY=socks5h must not build a media ProxyConnector when MATTERMOST_PROXY is unset."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("ALL_PROXY", "socks5h://proxy.example:1080")
    _install_fake_aiohttp_socks(monkeypatch)
    _requests, _sessions = _install_fake_aiohttp(monkeypatch)

    adapter = _mattermost()
    adapter._ws_loop = AsyncMock()
    try:
        assert await adapter.connect() is True
    finally:
        await adapter.disconnect()

    assert adapter._proxy_url is None
    assert adapter._media_proxy_session is None


@pytest.mark.asyncio
async def test_connect_returns_false_on_a_socks_proxy_error(monkeypatch):
    """aiohttp-socks' ProxyError is not a ClientError: users/me must fail closed and close sessions."""
    _clear_proxy_env(monkeypatch)
    module = _install_fake_aiohttp_socks(monkeypatch)
    _requests, sessions = _install_fake_aiohttp(
        monkeypatch, fail_with=module.ProxyError("proxy handshake failed"))

    adapter = _mattermost()
    assert await adapter.connect() is False
    assert sessions and all(session.closed for session in sessions)


@pytest.mark.asyncio
async def test_api_returns_empty_on_a_socks_proxy_error(monkeypatch):
    _clear_proxy_env(monkeypatch)
    module = _install_fake_aiohttp_socks(monkeypatch)
    adapter = _mattermost()
    adapter._session = _failing_session(module.ProxyError("proxy handshake failed"))

    assert await adapter._api_get("users/me") == {}


@pytest.mark.asyncio
async def test_upload_redacts_a_socks_proxy_error(monkeypatch, caplog):
    _clear_proxy_env(monkeypatch)
    module = _install_fake_aiohttp_socks(monkeypatch)
    password = "MattermostSocksUploadSecret"
    proxy = f"http://user:{password}@proxy.example:1080"
    adapter = _mattermost()
    adapter._redaction_proxy = proxy
    adapter._session = _failing_session(module.ProxyError(f"proxy handshake failed: {proxy}"))

    with caplog.at_level(logging.ERROR, logger="plugins.platforms.mattermost.adapter"):
        assert await adapter._upload_file("c1", b"x", "x.png") is None

    assert "network error" in caplog.text
    assert password not in caplog.text


@pytest.mark.asyncio
async def test_send_url_as_file_retries_and_falls_back_on_a_socks_proxy_error(monkeypatch):
    """ProxyError is not a ClientError: the media download loop must retry then send the link."""
    import contextlib

    from gateway.platforms.base import SendResult

    _clear_proxy_env(monkeypatch)
    module = _install_fake_aiohttp_socks(monkeypatch)
    monkeypatch.setattr("utils.url_safety.is_safe_url", lambda _url: True)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    adapter = _mattermost()
    adapter._closing = False
    attempts = []

    @contextlib.asynccontextmanager
    async def _failing_get(url, **_kwargs):
        attempts.append(url)
        raise module.ProxyError("proxy handshake failed")
        yield  # pragma: no cover

    monkeypatch.setattr(adapter, "_media_http_get", _failing_get)
    adapter.send = AsyncMock(return_value=SendResult(success=True, message_id="link"))
    result = await adapter._send_url_as_file("c1", "http://img.example/a.png", "caption", None)

    assert len(attempts) == 3  # two retries after the first failure
    assert result.success is True and result.link_fallback is True
    adapter.send.assert_awaited_once()


@pytest.mark.asyncio
async def test_post_timeout_does_not_resend_as_plain_text(monkeypatch):
    """An ambiguous POST /posts timeout may have committed the post: _send_with_retry must not retry it."""
    _clear_proxy_env(monkeypatch)
    adapter = _mattermost()

    class _Session:
        def __init__(self):
            self.posts = 0

        def post(self, url, **_kwargs):
            assert url.endswith("/api/v4/posts"), url
            self.posts += 1
            raise TimeoutError("response timed out")

    session = _Session()
    adapter._session = session
    result = await adapter._send_with_retry("c1", "slow reply")

    assert session.posts == 1
    assert result.success is False
    assert "timed out" in (result.error or "").lower()


@pytest.mark.asyncio
async def test_connect_returns_false_on_an_incomplete_socks_greeting(monkeypatch):
    """A SOCKS connection closed during its greeting raises IncompleteReadError, not aiohttp.ClientError."""
    _clear_proxy_env(monkeypatch)
    _requests, sessions = _install_fake_aiohttp(
        monkeypatch, fail_with=asyncio.IncompleteReadError(b"", 64))

    adapter = _mattermost()
    assert await adapter.connect() is False
    assert sessions and all(session.closed for session in sessions)
