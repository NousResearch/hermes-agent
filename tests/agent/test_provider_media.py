from __future__ import annotations

import base64
import importlib

import pytest

from agent import provider_media


def _save_video(url: str, **kwargs):
    return provider_media.save_url(
        "videos",
        url,
        prefix="provider-test",
        timeout=30,
        max_bytes=1024,
        chunk_size=64,
        content_types={"video/mp4": "mp4"},
        url_extensions=("mp4",),
        default_extension="mp4",
        label="Video",
        empty_error="empty: {url}",
        **kwargs,
    )


def _stub_fetch(monkeypatch, handler):
    """Route save_url's fetch through an httpx MockTransport and stub the URL
    policy check — SSRF behavior has dedicated tests in test_save_url_image.py;
    these pin the streaming/content-type/headers contract."""
    import httpx

    monkeypatch.setattr("utils.url_safety.is_safe_url", lambda url: True)
    monkeypatch.setattr(
        "utils.url_safety.create_ssrf_safe_client",
        lambda **kw: httpx.Client(transport=httpx.MockTransport(handler), **kw),
    )


def test_save_url_forwards_headers_and_streams_to_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    calls = []

    import httpx

    def handler(request):
        calls.append(request)
        return httpx.Response(200, headers={"Content-Type": "video/mp4"}, content=b"clip")

    _stub_fetch(monkeypatch, handler)

    path = _save_video(
        "https://api.example/videos/job/content",
        headers={"Authorization": "Bearer test"},
        require_known_content_type=True,
    )

    assert path.read_bytes() == b"clip"
    assert path.suffix == ".mp4"
    assert len(calls) == 1
    assert str(calls[0].url) == "https://api.example/videos/job/content"
    assert calls[0].headers["Authorization"] == "Bearer test"


def test_save_url_strict_content_type_rejects_non_video(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    import httpx

    _stub_fetch(
        monkeypatch,
        lambda request: httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"not a video"),
    )

    with pytest.raises(ValueError, match="unexpected Content-Type text/html"):
        _save_video(
            "https://api.example/videos/job/content",
            require_known_content_type=True,
        )

    assert not list(provider_media.cache_dir("videos").iterdir())


def test_save_url_redirect_scopes_caller_headers_to_first_hop_and_fails_closed(monkeypatch, tmp_path):
    """Caller auth headers (provider base_url fetches) go to the first hop only — a
    redirect target must never receive them — and a 3xx without ``Location`` is an
    error, never a cached body."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    calls = []

    import httpx

    def handler(request):
        calls.append(request)
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "/final"})
        if request.url.path == "/no-location":
            return httpx.Response(302, content=b"<html>3xx body</html>")
        return httpx.Response(200, headers={"Content-Type": "video/mp4"}, content=b"clip")

    _stub_fetch(monkeypatch, handler)

    path = _save_video(
        "https://api.example/start",
        headers={"Authorization": "Bearer test"},
        require_known_content_type=True,
    )

    assert path.read_bytes() == b"clip"
    assert len(calls) == 2
    assert calls[0].headers.get("Authorization") == "Bearer test"
    assert calls[1].headers.get("Authorization") is None

    with pytest.raises(ValueError, match="without a Location"):
        _save_video("https://api.example/no-location", require_known_content_type=True)
    assert list(provider_media.cache_dir("videos").iterdir()) == [path]


def test_save_url_trusted_origin_skips_private_check_on_first_hop_only(monkeypatch, tmp_path):
    """``trusted_origin=True`` (the caller built the URL from the operator's own
    provider ``base_url``) must let a LAN/loopback relay serve the first hop, but the
    cloud-metadata floor still applies and every redirect target is re-validated in
    full — a relay cannot bounce us to another internal address."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append((self.path, self.headers.get("Authorization")))
            if self.path == "/bounce":
                self.send_response(302)
                self.send_header("Location", "/content")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.end_headers()
            self.wfile.write(b"clip")

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"

        path = _save_video(f"{base}/content", headers={"Authorization": "Bearer test"},
                           require_known_content_type=True, trusted_origin=True)
        assert path.read_bytes() == b"clip"
        assert hits == [("/content", "Bearer test")]

        with pytest.raises(ValueError, match="SSRF safety check"):
            _save_video(f"{base}/bounce", headers={"Authorization": "Bearer test"},
                        require_known_content_type=True, trusted_origin=True)
        assert hits[1:] == [("/bounce", "Bearer test")]  # hop 2 (loopback) refused before connecting

        with pytest.raises(ValueError, match="always-blocked"):
            _save_video("http://169.254.169.254/latest/meta-data", trusted_origin=True)
        assert len(hits) == 2
    finally:
        server.shutdown()
        server.server_close()


SAVERS = [
    pytest.param("agent.image_gen_provider", "_MAX_INLINE_IMAGE_BYTES", "save_b64_image", True, id="b64-image"),
    pytest.param("agent.video_gen_provider", "_MAX_VIDEO_BYTES", "save_b64_video", True, id="b64-video"),
    pytest.param("agent.video_gen_provider", "_MAX_VIDEO_BYTES", "save_bytes_video", False, id="bytes-video"),
]


@pytest.mark.parametrize("module, cap_name, saver, encoded", SAVERS)
def test_inline_media_is_bounded_and_never_empty(monkeypatch, tmp_path, module, cap_name, saver, encoded):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    mod = importlib.import_module(module)
    monkeypatch.setattr(mod, cap_name, 1024)
    save = getattr(mod, saver)

    def body(size):
        raw = b"\x01" * size
        return base64.b64encode(raw).decode("ascii") if encoded else raw

    kept = save(body(1024))
    assert kept.stat().st_size == 1024
    for size, reason in ((1025, "exceeds"), (4096, "exceeds"), (0, "empty")):
        with pytest.raises(ValueError, match=reason):
            save(body(size))
    assert list(kept.parent.iterdir()) == [kept]


def test_oversize_base64_is_refused_before_it_is_decoded(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    from agent import image_gen_provider

    monkeypatch.setattr(image_gen_provider, "_MAX_INLINE_IMAGE_BYTES", 1024)
    encoded = base64.b64encode(b"\x01" * 4096).decode("ascii")
    monkeypatch.setattr(provider_media.base64, "b64decode", lambda *_a, **_k: pytest.fail("decoded an oversize body"))
    with pytest.raises(ValueError, match="exceeds"):
        image_gen_provider.save_b64_image(encoded)


def test_a_4k_png_sized_inline_image_is_still_saved(monkeypatch, tmp_path):
    """Inline base64 is the only copy of a paid image: the 25 MB URL cap must not apply to it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    from agent.image_gen_provider import save_b64_image

    size = 30 * 1024 * 1024
    assert save_b64_image(base64.b64encode(bytes(size)).decode("ascii")).stat().st_size == size
