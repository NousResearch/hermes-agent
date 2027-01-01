"""Materialization behaviour for api_server attachments.

Network I/O is injected. Real cache tests use the isolated HERMES_HOME.
"""
import base64
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gateway.platforms import api_server_attachments as mod
from gateway.platforms.api_server_attachments import (
    AttachmentRef,
    materialize_attachment,
    materialize_content,
    request_body_max_bytes,
)
from gateway.platforms.base import CachedMedia


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _marker(**attachment):
    return {"type": "__attachment__", "attachment": attachment}


class FakeCache:
    """Returns a cached-object stub with a ``context_note`` like the real cache."""

    def __init__(self, path="/cache/x"):
        self.path = path
        self.calls = []

    def __call__(self, data, filename=None, mime_type=None):
        self.calls.append((data, filename, mime_type))
        return SimpleNamespace(
            path=self.path,
            context_note=lambda: f"[image '{filename}' saved at: {self.path}]",
        )


class PathOnlyCache:
    """Cached-object stub without ``context_note`` (exercises the path-note fallback)."""

    def __init__(self):
        self.calls = []

    def __call__(self, data, filename=None, mime_type=None):
        self.calls.append((data, filename, mime_type))
        return SimpleNamespace(path=f"/cache/{filename}")


class FakeStore:
    def __init__(self, files=None):
        self._files = dict(files or {})

    def read(self, file_id):
        return self._files.get(file_id)

    def get(self, file_id):
        if file_id in self._files:
            return {"filename": "stored", "mime_type": "text/csv", "size": len(self._files[file_id])}


def _patch_dns(monkeypatch, address):
    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)


class _FakeAioContent:
    def __init__(self, chunks):
        self._chunks = chunks

    def iter_chunked(self, size):
        async def gen():
            for chunk in self._chunks:
                yield chunk

        return gen()


class _FakeAioResponse:
    def __init__(self, chunks):
        self.status = 200
        self.headers = {}
        self.content = _FakeAioContent(chunks)

    def raise_for_status(self):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeAioSession:
    chunks = []
    last_allow_redirects = None

    def __init__(self, timeout=None):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def get(self, url, allow_redirects=True):
        type(self).last_allow_redirects = allow_redirects
        return _FakeAioResponse(type(self).chunks)


# ---------------------------------------------------------------------------
# base64 / dedup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_base64_oversized_checked_before_decode():
    # Same length as the valid encoding of 100 bytes, but with invalid padding
    # characters: if decode were attempted first this would fail as malformed
    # base64, not as too large.
    valid = _b64(b"x" * 100)
    assert len(valid) == 136 and valid.endswith("==")
    bad = valid[:-2] + "!!"
    assert len(bad) == len(valid)
    cache = FakeCache()
    with pytest.raises(ValueError) as excinfo:
        await materialize_attachment(
            AttachmentRef(kind_hint=None, source="base64", data=bad, filename="big.bin"),
            cache_fn=cache, max_bytes=10)
    assert "too large" in str(excinfo.value)
    assert "malformed" not in str(excinfo.value)
    assert cache.calls == []


@pytest.mark.asyncio
async def test_dedup_shared_seen_calls_cache_once():
    cache = Mock(return_value=CachedMedia("/cache/x", "text/plain", "document", "first.txt"))
    seen = {}
    parts = []
    for filename in ("first.txt", "second.bin", "second.txt", "sound.wav", "image.png"):
        ref = AttachmentRef(kind_hint=None, source="base64", data=_b64(b"same bytes"),
                            filename=filename)
        result = await materialize_attachment(ref, cache_fn=cache, max_bytes=1000, seen=seen)
        assert result.path == "/cache/x"
        parts.extend(mod.ref_to_parts(ref, result))
    cache.assert_called_once()
    assert cache.return_value.display_name == "first.txt"
    assert parts == [
        {"type": "text", "text": "[Content of first.txt]: same bytes"},
        {"type": "text", "text": "[document 'second.bin' saved at: /cache/x]"},
        {"type": "text", "text": "[Content of second.txt]: same bytes"},
        {"type": "text", "text": "[audio 'sound.wav' saved at: /cache/x]"},
        {"type": "text", "text": "[document 'image.png' saved at: /cache/x]"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_name", ["broken.png", "original.bin"])
async def test_dedup_real_cache_invalid_png_stays_document(first_name):
    seen = {}
    data = _b64(b"not a PNG")
    first = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="base64", data=data, filename=first_name), seen=seen)
    second = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="base64", data=data, filename="broken.png"), seen=seen)

    assert (first.kind, first.data_url) == ("document", None)
    assert (second.kind, second.data_url) == ("document", None)
    assert first.path == second.path


@pytest.mark.asyncio
async def test_dedup_does_not_inherit_image_mime():
    cache = Mock(return_value=CachedMedia("/cache/x", "image/png", "image", "image.png"))
    seen = {}
    data = _b64(b"no image signature")
    image = AttachmentRef(kind_hint=None, source="base64", data=data, filename="image.png")
    binary = AttachmentRef(kind_hint=None, source="base64", data=data, filename="second.bin")
    first = await materialize_attachment(image, cache_fn=cache, seen=seen)
    second = await materialize_attachment(binary, cache_fn=cache, seen=seen)

    cache.assert_called_once()
    assert first.path == second.path
    assert (first.kind, first.mime) == ("image", "image/png")
    assert (second.kind, second.mime) == ("document", "application/octet-stream")
    assert mod.ref_to_parts(image, first) == [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
    ]
    assert mod.ref_to_parts(binary, second) == [
        {"type": "text", "text": "[document 'second.bin' saved at: /cache/x]"},
    ]


# ---------------------------------------------------------------------------
# file_id
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("recorded_size", "reads"), [(5, 0), (4, 1)])
async def test_file_id_checks_recorded_and_actual_size_before_caching(recorded_size, reads):
    store = Mock()
    store.get.return_value = {"size": recorded_size}
    store.read.return_value = b"hello"
    cache = FakeCache()
    with pytest.raises(ValueError, match="^file_too_large:"):
        await materialize_attachment(
            AttachmentRef(kind_hint=None, source="file_id", file_id="file_1"),
            files_store=store, cache_fn=cache, max_bytes=4)
    assert store.read.call_count == reads
    assert cache.calls == []


@pytest.mark.asyncio
async def test_file_id_from_fake_store():
    cache = FakeCache()
    result = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="file_id", file_id="file_1",
                      filename="note.txt"),
        files_store=FakeStore({"file_1": b"hello note"}), cache_fn=cache, max_bytes=1000)
    assert (result.kind, result.mime, result.text) == ("document", "text/plain", "hello note")
    assert result.path == "/cache/x"
    assert len(cache.calls) == 1


@pytest.mark.asyncio
async def test_file_id_uses_upload_metadata():
    result = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="file_id", file_id="file_1"),
        files_store=FakeStore({"file_1": b"a,b"}), cache_fn=FakeCache())
    assert (result.filename, result.mime) == ("stored", "text/csv")


@pytest.mark.asyncio
async def test_unsupported_image_cached_as_document(monkeypatch):
    fallback = Mock(return_value="/cache/image.svg")
    monkeypatch.setattr("gateway.platforms.base.cache_document_from_bytes", fallback)
    result = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="base64", data=_b64(b"<svg/>"), filename="image.svg"),
        cache_fn=lambda data: None)
    fallback.assert_called_once_with(b"<svg/>", "image.svg")
    assert (result.kind, result.data_url, result.path) == ("document", None, "/cache/image.svg")


@pytest.mark.asyncio
async def test_file_id_unknown_raises_file_not_found():
    with pytest.raises(ValueError, match="file_not_found"):
        await materialize_attachment(
            AttachmentRef(kind_hint=None, source="file_id", file_id="file_999"),
            files_store=FakeStore({"file_1": b"hi"}), cache_fn=FakeCache(), max_bytes=1000)


# ---------------------------------------------------------------------------
# url via injected fetch_url
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_url_fetch_url_fake_receives_max_bytes():
    calls = []

    async def fetch(url, max_bytes):
        calls.append((url, max_bytes))
        return b"hello note"

    result = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="url", url="https://example.com/note.txt",
                      filename="note.txt"),
        fetch_url=fetch, cache_fn=FakeCache(), max_bytes=1000)
    assert calls == [("https://example.com/note.txt", 1000)]
    assert result.text == "hello note"


@pytest.mark.asyncio
async def test_url_fetch_url_error_propagates():
    async def failing(url, max_bytes):
        raise RuntimeError("fetch boom")

    with pytest.raises(RuntimeError, match="fetch boom"):
        await materialize_attachment(
            AttachmentRef(kind_hint=None, source="url", url="https://example.com/note.txt",
                          filename="note.txt"),
            fetch_url=failing, cache_fn=FakeCache(), max_bytes=1000)


# ---------------------------------------------------------------------------
# url via default fetcher: SSRF rejection and streaming cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_url_http_rejected_as_ssrf(monkeypatch):
    dns_calls = []
    transport_calls = []

    def fake_getaddrinfo(host, port, *args, **kwargs):
        dns_calls.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    class _RecordingSession:
        def __init__(self, *args, **kwargs):
            transport_calls.append("session")

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(
        mod, "aiohttp",
        SimpleNamespace(ClientSession=_RecordingSession,
                        ClientTimeout=lambda total: ("timeout", total)))
    # The scheme guard must reject http:// itself (ssrf_blocked:<full url>), not
    # fall through to a DNS failure (which reports only the hostname).
    with pytest.raises(ValueError, match=r"^ssrf_blocked:http://example\.com/a\.pdf$"):
        await materialize_attachment(
            AttachmentRef(kind_hint=None, source="url", url="http://example.com/a.pdf",
                          filename="a.pdf"),
            cache_fn=FakeCache(), max_bytes=1000)
    assert dns_calls == []
    assert transport_calls == []


@pytest.mark.asyncio
async def test_url_private_ip_rejected_as_ssrf(monkeypatch):
    _patch_dns(monkeypatch, "127.0.0.1")
    with pytest.raises(ValueError, match="ssrf_blocked"):
        await materialize_attachment(
            AttachmentRef(kind_hint=None, source="url", url="https://127.0.0.1/a.pdf",
                          filename="a.pdf"),
            cache_fn=FakeCache(), max_bytes=1000)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [None, 500])
async def test_url_transport_and_status_errors(monkeypatch, status):
    _patch_dns(monkeypatch, "93.184.216.34")

    class Session(_FakeAioSession):
        def get(self, url, allow_redirects=True):
            if status is None:
                raise mod.aiohttp.ClientConnectionError()
            response = _FakeAioResponse([])
            response.status = status
            return response

    monkeypatch.setattr(mod.aiohttp, "ClientSession", Session)
    with pytest.raises(ValueError, match=r"^file_download_failed:"):
        await mod._fetch_url_bytes("https://example.com/file", 100)


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [
    "https://100.64.0.1/x",
    "https://100.100.100.200/latest/meta-data/",
])
async def test_fetch_url_bytes_blocked_literals_never_request(monkeypatch, url):
    calls = []

    class RecordingSession(_FakeAioSession):
        def get(self, url, allow_redirects=True):
            calls.append(url)
            return _FakeAioResponse([b"leaked"])

    monkeypatch.setattr(mod.aiohttp, "ClientSession", RecordingSession)
    with pytest.raises(ValueError, match=r"^ssrf_blocked:"):
        await mod._fetch_url_bytes(url, 1024)
    assert calls == []


@pytest.mark.asyncio
async def test_fetch_url_bytes_public_url_returns_body(monkeypatch):
    async def allow_all(_url):
        return True

    monkeypatch.setattr("utils.url_safety.async_is_safe_url", allow_all)
    monkeypatch.setattr(_FakeAioSession, "chunks", [b"hello ", b"world"])
    monkeypatch.setattr(mod.aiohttp, "ClientSession", _FakeAioSession)
    assert await mod._fetch_url_bytes("https://example.com/file.txt", 1024) == b"hello world"


@pytest.mark.asyncio
async def test_fetch_url_bytes_redirect_to_private_address_blocked(monkeypatch):
    calls = []

    class RedirectSession(_FakeAioSession):
        def get(self, url, allow_redirects=True):
            calls.append(url)
            response = _FakeAioResponse([])
            response.status = 302
            response.headers = {"Location": "https://127.0.0.1/secret"}
            return response

    async def safe_unless_private(url):
        return "127.0.0.1" not in url

    monkeypatch.setattr("utils.url_safety.async_is_safe_url", safe_unless_private)
    monkeypatch.setattr(mod.aiohttp, "ClientSession", RedirectSession)
    with pytest.raises(ValueError, match=r"^ssrf_blocked:"):
        await mod._fetch_url_bytes("https://example.com/start", 1024)
    assert calls == ["https://example.com/start"]


@pytest.mark.asyncio
async def test_fetch_url_bytes_redirect_to_http_blocked(monkeypatch):
    calls = []

    class RedirectSession(_FakeAioSession):
        def get(self, url, allow_redirects=True):
            calls.append(url)
            response = _FakeAioResponse([])
            response.status = 302
            response.headers = {"Location": "http://example.com/plain"}
            return response

    async def allow_all(_url):
        return True

    monkeypatch.setattr("utils.url_safety.async_is_safe_url", allow_all)
    monkeypatch.setattr(mod.aiohttp, "ClientSession", RedirectSession)
    with pytest.raises(ValueError, match=r"^ssrf_blocked:"):
        await mod._fetch_url_bytes("https://example.com/start", 1024)
    assert calls == ["https://example.com/start"]


@pytest.mark.asyncio
async def test_url_streaming_cap_via_default_fetch(monkeypatch):
    # 6 + 6 bytes across chunks, cap 10: each chunk passes on its own, so only
    # the cumulative total exceeds the cap. The streaming read must reject it
    # (not just a Content-Length check), remapped to file_too_large.
    _patch_dns(monkeypatch, "93.184.216.34")
    monkeypatch.setattr(_FakeAioSession, "chunks", [b"hello ", b"world!"])
    monkeypatch.setattr(mod.aiohttp, "ClientSession", _FakeAioSession)
    with pytest.raises(ValueError, match="file_too_large"):
        await materialize_attachment(
            AttachmentRef(kind_hint=None, source="url",
                          url="https://93.184.216.34/a.txt", filename="a.txt"),
            cache_fn=FakeCache(), max_bytes=10)


# ---------------------------------------------------------------------------
# materialize_content
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_materialize_content_non_user_role_rejected():
    cache = FakeCache()
    with pytest.raises(ValueError, match="invalid_content_part"):
        await materialize_content(
            [_marker(kind_hint=None, source="base64", data=_b64(b"hi"),
                     filename="note.txt")],
            role="assistant", cache_fn=cache, max_bytes=1000)
    assert cache.calls == []


@pytest.mark.asyncio
async def test_materialize_content_text_document_inlined():
    out = await materialize_content(
        [{"type": "text", "text": "before"},
         _marker(kind_hint=None, source="base64", data=_b64(b"hello note"),
                 filename="note.txt")],
        role="user", cache_fn=FakeCache(), max_bytes=1000)
    assert out[0] == {"type": "text", "text": "before"}
    assert out[1]["type"] == "text"
    assert "[Content of note.txt]:" in out[1]["text"]
    assert "hello note" in out[1]["text"]


@pytest.mark.asyncio
async def test_materialize_content_pdf_uses_path_note():
    out = await materialize_content(
        [_marker(kind_hint=None, source="base64", data=_b64(b"%PDF-1.4 fake"),
                 filename="doc.pdf")],
        role="user", cache_fn=PathOnlyCache(), max_bytes=1000)
    assert out == [{"type": "text",
                    "text": "[Attachment 'doc.pdf' saved at: /cache/doc.pdf]"}]


@pytest.mark.asyncio
async def test_materialize_content_image_data_url_preserves_detail():
    png = b"\x89PNG\r\n\x1a\n" + b"fake-png"
    out = await materialize_content(
        [_marker(kind_hint=None, source="base64", data=_b64(png),
                 filename="pic.png", detail="high")],
        role="user", cache_fn=FakeCache(), max_bytes=1000)
    assert out[0]["type"] == "image_url"
    assert out[0]["image_url"]["detail"] == "high"
    url = out[0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == png


# ---------------------------------------------------------------------------
# request_body_max_bytes
# ---------------------------------------------------------------------------


def test_request_body_max_bytes_scales_with_limit(monkeypatch):
    monkeypatch.setattr(mod, "get_inbound_media_max_bytes", lambda: 300)
    assert request_body_max_bytes() == (300 * 4 + 2) // 3 + 1_048_576


def test_request_body_max_bytes_zero_limit_is_unlimited(monkeypatch):
    monkeypatch.setattr(mod, "get_inbound_media_max_bytes", lambda: 0)
    assert request_body_max_bytes() == 0


# ---------------------------------------------------------------------------
# text/plain without an extension (P2.3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_text_plain_no_extension_inlined():
    cache = FakeCache()
    result = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="base64", data=_b64(b"hello readme"),
                      filename="README", mime="text/plain"),
        cache_fn=cache, max_bytes=1000)
    assert (result.kind, result.mime, result.filename) == ("document", "text/plain", "README")
    assert result.text == "hello readme"
    assert result.path == "/cache/x"
    assert len(cache.calls) == 1


@pytest.mark.asyncio
async def test_text_plain_no_extension_binary_cached_not_inlined():
    cache = FakeCache()
    result = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="base64", data=_b64(b"\xff\xfe\x00binary"),
                      filename="README", mime="text/plain"),
        cache_fn=cache, max_bytes=1000)
    assert result.kind == "document"
    assert result.text is None
    assert result.path == "/cache/x"
    assert len(cache.calls) == 1


@pytest.mark.asyncio
async def test_text_plain_unnamed_invalid_utf8_cached_not_inlined():
    cache = FakeCache()
    result = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="base64", data=_b64(b"\xff\xfe\x00binary"),
                      mime="text/plain"),
        cache_fn=cache, max_bytes=1000)
    assert (result.kind, result.mime) == ("document", "text/plain")
    assert result.text is None
    assert result.path == "/cache/x"
    assert len(cache.calls) == 1


# ---------------------------------------------------------------------------
# kind_hint tie-breaker through materialization
# ---------------------------------------------------------------------------


class RecordingCache:
    """Accepts ``default_kind`` like the real cache and records every call."""

    def __init__(self):
        self.calls = []

    def __call__(self, data, filename=None, mime_type=None, default_kind=None):
        self.calls.append((data, filename, mime_type, default_kind))
        return SimpleNamespace(path="/cache/x")


@pytest.mark.asyncio
async def test_materialize_kind_hint_threaded_when_inconclusive():
    cache = RecordingCache()
    result = await materialize_attachment(
        AttachmentRef(kind_hint="audio", source="base64",
                      data=_b64(b"plain unrecognized bytes")),
        cache_fn=cache, max_bytes=1000)
    assert (result.kind, result.mime) == ("audio", "application/octet-stream")
    # Authoritative classification, not the (absent) label, reaches the cache.
    assert cache.calls == [(b"plain unrecognized bytes", "attachment",
                            "application/octet-stream", "audio")]


@pytest.mark.asyncio
async def test_materialize_kind_hint_does_not_override_sniff():
    cache = RecordingCache()
    png = b"\x89PNG\r\n\x1a\n" + b"fake-png"
    result = await materialize_attachment(
        AttachmentRef(kind_hint="audio", source="base64", data=_b64(png),
                      filename="x.png", mime="image/png"),
        cache_fn=cache, max_bytes=1000)
    assert (result.kind, result.mime) == ("image", "image/png")
    assert cache.calls == [(png, "x.png", "image/png", "image")]


@pytest.mark.asyncio
async def test_materialize_real_cache_mp3_named_png_is_audio():
    # Real cache_media_bytes_async (conftest-isolated HERMES_HOME): sniffed
    # audio must not be downgraded to a document by the .png / image/png label.
    mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"mp3-payload"
    result = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="base64", data=_b64(mp3),
                      filename="x.png", mime="image/png"),
        max_bytes=1000)
    assert (result.kind, result.mime) == ("audio", "audio/mpeg")
    assert result.cached is not None and result.cached.kind == "audio"
    assert "audio" in Path(result.path).parts
    assert Path(result.path).suffix == ".mp3"
    assert "documents" not in Path(result.path).parts


@pytest.mark.asyncio
async def test_materialize_real_cache_ftyp_m4a_named_mp4_is_audio():
    m4a = b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00" + b"payload"
    result = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="base64", data=_b64(m4a),
                      filename="x.mp4", mime="video/mp4"),
        max_bytes=1000)
    assert (result.kind, result.mime) == ("audio", "audio/mp4")
    assert result.cached is not None
    assert (result.cached.kind, result.cached.media_type) == ("audio", "audio/mp4")
    assert "audio" in Path(result.path).parts
    assert Path(result.path).suffix == ".m4a"
    assert "videos" not in Path(result.path).parts


@pytest.mark.asyncio
async def test_materialize_real_cache_audio_webm_is_audio_not_video():
    webm = b"\x1a\x45\xdf\xa3" + b"\x00" * 16
    result = await materialize_attachment(
        AttachmentRef(kind_hint=None, source="base64", data=_b64(webm),
                      filename="voice.webm", mime="audio/webm"),
        max_bytes=1000)
    assert (result.kind, result.mime) == ("audio", "audio/webm")
    assert result.cached is not None
    assert (result.cached.kind, result.cached.media_type) == ("audio", "audio/webm")
    assert "audio" in Path(result.path).parts
    assert Path(result.path).suffix == ".webm"
    assert "videos" not in Path(result.path).parts


# ---------------------------------------------------------------------------
# text injection gated on authoritative classification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("payload", "mime", "ext"), [
    (b"%PDF-1.4 fakepdf", "application/pdf", ".pdf"),
    (b"PK\x03\x04fakezip", "application/zip", ".zip"),
])
async def test_materialize_content_sniffed_binary_named_txt_not_inlined(payload, mime, ext):
    out = await materialize_content(
        [_marker(kind_hint=None, source="base64", data=_b64(payload),
                 filename="notes.txt", mime="text/plain")],
        role="user", cache_fn=PathOnlyCache(), max_bytes=1000)
    assert out == [{"type": "text",
                    "text": f"[Attachment 'notes.txt' saved at: /cache/notes{ext}]"}]
