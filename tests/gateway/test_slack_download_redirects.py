"""Authenticated Slack downloads retain the token only on validated CDN hops."""
import asyncio
import socket
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest


if "slack_bolt" not in sys.modules:
    for name in (
        "slack_bolt", "slack_bolt.adapter", "slack_bolt.adapter.socket_mode",
        "slack_bolt.adapter.socket_mode.async_handler", "slack_bolt.async_app",
        "slack_sdk", "slack_sdk.web", "slack_sdk.web.async_client", "slack_sdk.errors",
    ):
        sys.modules.setdefault(name, MagicMock())

from gateway.config import PlatformConfig
import plugins.platforms.slack.adapter as slack_adapter_mod
from plugins.platforms.slack.adapter import SlackAdapter


START = "https://files.slack.com/files-pri/TSECOND-F123/image.png"
ORIGIN = "https://files-origin.slack.com/files-pri/TSECOND-F123/image.png"
IMAGE = b"\x89PNG\r\n\x1a\nimage bytes"
TOKEN = "test-download-token"


@pytest.fixture
def adapter(monkeypatch):
    adapter = SlackAdapter.__new__(SlackAdapter)
    adapter.config = PlatformConfig(token="primary-test-token")
    adapter._team_clients = {"TSECOND": SimpleNamespace(token=TOKEN)}
    # Exercise the real URL validators without external DNS or network access.
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **kw: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (
            "169.254.169.254" if host == "169.254.169.254" else "93.184.216.34", 443)),
    ])
    return adapter


@pytest.fixture
def install_transport(monkeypatch):
    def install(handler):
        def client(**kwargs):
            return httpx.AsyncClient(**kwargs, transport=httpx.MockTransport(handler), trust_env=False)
        # MockTransport has no TCP backend to DNS-pin. Replace only the factory;
        # httpx redirect/header handling and the production response hook stay real.
        monkeypatch.setattr("utils.url_safety.create_ssrf_safe_async_client", client)
    return install


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_enterprise_grid_redirect_retains_bearer(adapter, install_transport, status):
    requests = []

    def serve(request):
        requests.append(request)
        if str(request.url) == START:
            return httpx.Response(status, headers={"location": ORIGIN})
        assert str(request.url) == ORIGIN
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return httpx.Response(200, headers={"content-type": "text/html"}, content=b"sign in")
        return httpx.Response(200, headers={"content-type": "image/png"}, content=IMAGE)

    install_transport(serve)
    assert asyncio.run(adapter._download_slack_file_bytes(START)) == IMAGE
    assert [request.headers.get("Authorization") for request in requests] == [
        f"Bearer {TOKEN}", f"Bearer {TOKEN}",
    ]


@pytest.mark.parametrize("target", [
    # A Slack file path on each, so only the host/scheme check can refuse them.
    "https://evil.example.com/files-pri/TSECOND-F123/image.png",
    "https://files.slack.com.evil.example.com/files-pri/TSECOND-F123/image.png",
    "http://files-origin.slack.com/files-pri/TSECOND-F123/image.png",
    "https://169.254.169.254/latest/meta-data/",
])
def test_redirect_refuses_untrusted_target(adapter, install_transport, target):
    requests = []

    def serve(request):
        requests.append(request)
        if str(request.url) != START:
            assert "Authorization" not in request.headers, "bearer reached an untrusted target"
            return httpx.Response(200, content=b"not Slack")
        return httpx.Response(302, headers={"location": target})

    install_transport(serve)
    with pytest.raises(ValueError, match="Blocked"):
        asyncio.run(adapter._download_slack_file_bytes(START))
    assert [str(request.url) for request in requests] == [START]


def test_redirect_rejects_slack_host_resolving_private(adapter, install_transport, monkeypatch):
    requests = []

    def resolve(host, *args, **kwargs):
        ip = "10.0.0.1" if host == "files-origin.slack.com" else "93.184.216.34"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)

    def serve(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": ORIGIN})

    install_transport(serve)
    with pytest.raises(ValueError, match="Blocked"):
        asyncio.run(adapter._download_slack_file_bytes(START))
    assert len(requests) == 1


def test_every_redirect_checks_cdn_allowlist(adapter, install_transport):
    requests = []

    def serve(request):
        requests.append(request)
        assert request.url.host in {"files.slack.com", "files-origin.slack.com"}
        target = (ORIGIN if str(request.url) == START
                  else "https://evil.example.com/files-pri/TSECOND-F123/image.png")
        return httpx.Response(302, headers={"location": target})

    install_transport(serve)
    with pytest.raises(ValueError, match="Blocked non-Slack-CDN"):
        asyncio.run(adapter._download_slack_file_bytes(START))
    assert [str(request.url) for request in requests] == [START, ORIGIN]


def test_relative_redirects_allow_three_hops(adapter, install_transport):
    requests = []

    def serve(request):
        requests.append(request)
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        if len(requests) <= 3:
            return httpx.Response(302, headers={"location": f"/files-pri/TSECOND-F123/hop-{len(requests)}"})
        return httpx.Response(200, content=IMAGE)

    install_transport(serve)
    assert asyncio.run(adapter._download_slack_file_bytes(START)) == IMAGE
    assert [request.url.path for request in requests[1:]] == [
        f"/files-pri/TSECOND-F123/hop-{n}" for n in (1, 2, 3)]


@pytest.mark.parametrize("target, error", [
    # A file the token can't read: Slack sends the client to its sign-in page.
    ("https://acme.slack.com/?redir=%2Ffiles-pri%2FTSECOND-F123%2Fimage.png", "HTML instead of"),
    ("https://files-origin.slack.com/intl/en-gb/api/auth.test", "Blocked non-Slack-CDN"),
])
def test_redirect_off_file_routes_never_carries_bearer(adapter, install_transport, target, error):
    requests = []

    def serve(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": target})

    install_transport(serve)
    with pytest.raises(ValueError, match=error):
        asyncio.run(adapter._download_slack_file_bytes(START))
    assert [str(request.url) for request in requests] == [START]


def test_redirect_loop_is_bounded(adapter, install_transport):
    requests = []

    def serve(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": ORIGIN})

    install_transport(serve)
    with pytest.raises(ValueError, match="Too many Slack file redirects"):
        asyncio.run(adapter._download_slack_file_bytes(START))
    assert len(requests) == 4


@pytest.mark.parametrize("failure", [429, 503, "timeout"])
def test_redirected_download_retries_from_original_url(adapter, install_transport, monkeypatch, failure):
    requests = []
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)

    def serve(request):
        requests.append(request)
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        if str(request.url) == START:
            return httpx.Response(302, headers={"location": ORIGIN})
        if len(requests) < 6:
            if failure == "timeout":
                raise httpx.ReadTimeout("test timeout", request=request)
            return httpx.Response(failure)
        return httpx.Response(200, content=IMAGE)

    install_transport(serve)
    assert asyncio.run(adapter._download_slack_file_bytes(START)) == IMAGE
    assert [str(request.url) for request in requests] == [START, ORIGIN] * 3
    assert [call.args for call in sleep.await_args_list] == [(1.5,), (3.0,)]


def test_html_reject_explains_enterprise_grid_redirect(adapter, install_transport):
    install_transport(lambda request: httpx.Response(
        200, headers={"content-type": "text/html"}, content=b"sign in"))
    with pytest.raises(ValueError):
        asyncio.run(adapter._download_slack_file_bytes(START))


def _set_media_cap(monkeypatch, limit):
    """``gateway.max_inbound_media_bytes`` as both the Slack adapter and the shared reader see it."""
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes", lambda: limit)
    monkeypatch.setattr(slack_adapter_mod, "get_inbound_media_max_bytes", lambda: limit)


class _CountingStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.bytes_read = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.bytes_read += len(chunk)
            yield chunk

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("content_length", ["3072", None, "1"])
def test_download_limit_stops_before_buffering_entire_body(
    adapter, install_transport, monkeypatch, content_length,
):
    """Both an honest length and an absent/understated one respect the configured cap."""
    _set_media_cap(monkeypatch, 1024)
    stream = _CountingStream([b"x" * 768] * 4)
    headers = {"content-type": "video/mp4"}
    if content_length is not None:
        headers["content-length"] = content_length
    install_transport(lambda request: httpx.Response(200, headers=headers, stream=stream))

    with pytest.raises(ValueError, match="too large"):
        asyncio.run(adapter._download_slack_file_bytes(START))

    assert stream.bytes_read <= 1024 + 768  # at most one incoming chunk beyond the cap
    if content_length == "3072":
        assert stream.bytes_read == 0
    assert stream.closed


@pytest.mark.parametrize("limit, size", [(1024, 1024), (0, 3072), (-1, 3072)])  # 0 / negative: no cap
def test_download_limit_accepts_boundary_and_disabled_cap(
    adapter, install_transport, monkeypatch, limit, size,
):
    _set_media_cap(monkeypatch, limit)
    payload = b"x" * size
    stream = _CountingStream([payload])
    install_transport(lambda request: httpx.Response(200, stream=stream))

    assert asyncio.run(adapter._download_slack_file_bytes(START)) == payload
    assert stream.closed


def test_document_stream_stops_at_the_document_cap_when_its_size_is_understated(
    adapter, install_transport, monkeypatch,
):
    """A document reporting a small size streams under the document cap (here 1 KB, below a 1 MB
    media cap), not only the media cap; the notice names the limit that stopped it."""
    _set_media_cap(monkeypatch, 1024 * 1024)
    monkeypatch.setattr(slack_adapter_mod, "_SLACK_MAX_DOCUMENT_BYTES", 1024)
    stream = _CountingStream([b"x" * 768] * 4)
    install_transport(lambda request: httpx.Response(200, stream=stream))
    document = {"name": "sample.txt", "size": 512}

    with pytest.raises(ValueError, match="too large") as exc_info:
        asyncio.run(adapter._cache_slack_file("document", document, START, "text/plain", "TSECOND"))

    assert stream.bytes_read <= 1024 + 768
    assert stream.closed
    assert "over the 1.0 KB attachment limit" in adapter._describe_slack_download_failure(
        exc_info.value, file_obj=document)
