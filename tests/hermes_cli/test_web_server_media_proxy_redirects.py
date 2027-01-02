"""``/api/media/proxy`` re-checks the host allowlist on every redirect hop."""

import httpx
import pytest
from fastapi import HTTPException, Request

from hermes_cli.web_routers import files

_PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 8


def _route_through(monkeypatch, handler):
    """Serve every outbound request of the route from ``handler`` (real httpx client)."""
    real_client = httpx.AsyncClient

    class _Client(real_client):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    monkeypatch.setattr(files, "_require_token", lambda request: None)


def _image(request):
    return httpx.Response(200, headers={"content-type": "image/png"}, content=_PNG)


@pytest.mark.asyncio
async def test_redirect_off_the_allowlist_is_not_followed(monkeypatch):
    fetched = []

    def handler(request):
        fetched.append(request.url.host)
        if request.url.host == "v3.fal.media":
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/x.png"})
        return _image(request)

    _route_through(monkeypatch, handler)
    with pytest.raises(HTTPException) as exc:
        await files.proxy_remote_media("https://v3.fal.media/media/abc", request=None)
    assert exc.value.status_code == 403
    assert fetched == ["v3.fal.media"]


@pytest.mark.asyncio
@pytest.mark.parametrize("redirected", [False, True])
@pytest.mark.parametrize("address", ["::1", "::ffff:127.0.0.1"])
async def test_ipv6_zone_id_does_not_match_the_allowlist(monkeypatch, address, redirected):
    fetched = []
    literal = f"http://[{address}%.fal.media]/x.png"

    def handler(request):
        fetched.append(request.url.host)
        if request.url.host == "v3.fal.media":
            return httpx.Response(302, headers={"location": literal})
        return _image(request)

    _route_through(monkeypatch, handler)
    url = "https://v3.fal.media/media/abc" if redirected else literal
    with pytest.raises(HTTPException) as exc:
        await files.proxy_remote_media(url, request=None)
    assert exc.value.status_code == 403
    assert fetched == (["v3.fal.media"] if redirected else [])


@pytest.mark.asyncio
async def test_redirect_between_allowlisted_hosts_is_followed(monkeypatch):
    def handler(request):
        if request.url.host == "fal.run":
            return httpx.Response(302, headers={"location": "https://v3.fal.media/media/abc"})
        return _image(request)

    _route_through(monkeypatch, handler)
    result = await files.proxy_remote_media("https://fal.run/files/abc", request=None)
    assert result["data_url"].startswith("data:image/png;base64,")


@pytest.mark.asyncio
async def test_relative_redirects_resolve_and_stop_at_the_cap(monkeypatch):
    fetched = []

    def handler(request):
        fetched.append(request.url.path)
        return httpx.Response(302, headers={"location": f"/hop/{len(fetched)}"})

    _route_through(monkeypatch, handler)
    with pytest.raises(HTTPException) as exc:
        await files.proxy_remote_media("https://v3.fal.media/media/abc", request=None)
    assert exc.value.status_code == 502
    assert fetched == ["/media/abc", "/hop/1", "/hop/2", "/hop/3"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("chunks", "status", "reads"), [
    ([b"ab", b"cd"], 200, 2),
    ([b"ab", b"cde", b"tail"], 413, 2),
])
async def test_proxy_bounds_reads_across_redirect(monkeypatch, chunks, status, reads):
    monkeypatch.setattr(files, "_MEDIA_MAX_BYTES", 4)
    seen = []
    closed = []

    class Body(httpx.AsyncByteStream):
        def __init__(self, path):
            self.path = path

        async def __aiter__(self):
            for chunk in chunks:
                seen.append(self.path)
                yield chunk

        async def aclose(self):
            closed.append(self.path)

    def handler(request):
        stream = Body(request.url.path)
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "/image"}, stream=stream)
        return httpx.Response(200, headers={"content-type": "image/png"}, stream=stream)

    _route_through(monkeypatch, handler)
    url = "https://fal.run/start"
    request = Request({"type": "http"})
    if status == 200:
        result = await files.proxy_remote_media(url, request=request)
        assert result == {"data_url": "data:image/png;base64,YWJjZA=="}
    else:
        with pytest.raises(HTTPException) as exc:
            await files.proxy_remote_media(url, request=request)
        assert exc.value.status_code == status
    assert seen == ["/image"] * reads
    assert closed == ["/start", "/image"]

@pytest.mark.asyncio
async def test_proxy_requests_identity_and_skips_encoded_body(monkeypatch):
    encodings = []
    response = httpx.Response(
        200, headers={"content-type": "image/png", "content-encoding": "gzip"}, stream=httpx.ByteStream(b"")
    )

    def handler(request):
        encodings.append(request.headers.get("accept-encoding"))
        return response

    _route_through(monkeypatch, handler)
    with pytest.raises(HTTPException) as exc:
        await files.proxy_remote_media("https://fal.run/image", Request({"type": "http"}))
    assert exc.value.status_code == 502
    assert encodings == ["identity"]
    assert not response.is_stream_consumed
