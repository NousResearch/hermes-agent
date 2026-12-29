"""Tests for MCP serverInfo.icons extraction and SSRF/XSS sanitization."""

from __future__ import annotations

import base64
from types import SimpleNamespace

from tools.mcp.server_icons import (
    MAX_DATA_URI_CHARS,
    extract_server_icons,
    sanitize_advertised_icon_src,
)


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


class TestSanitizeAdvertisedIconSrc:
    def test_accepts_inline_png_and_safe_svg(self):
        png = "data:image/png;base64," + _b64("fake-png-bytes")
        svg = "data:image/svg+xml;base64," + _b64('<svg viewBox="0 0 16 16"><circle r="6"/></svg>')
        assert sanitize_advertised_icon_src(png) == png
        assert sanitize_advertised_icon_src(svg) == svg

    def test_rejects_scripted_svg_and_non_image_data_uris(self):
        xss_svg = "data:image/svg+xml;base64," + _b64("<svg><script>alert(1)</script></svg>")
        handler_svg = "data:image/svg+xml;base64," + _b64('<svg onload="alert(1)"/>')
        html = "data:text/html;base64," + _b64("<script>alert(1)</script>")
        oversized = "data:image/png;base64," + ("A" * (MAX_DATA_URI_CHARS + 4))
        assert sanitize_advertised_icon_src(xss_svg) is None
        assert sanitize_advertised_icon_src(handler_svg) is None
        assert sanitize_advertised_icon_src(html) is None
        assert sanitize_advertised_icon_src(oversized) is None

    def test_accepts_same_origin_https_and_relative_paths(self):
        server = "https://mcp.acme.example/v1/mcp"
        assert (
            sanitize_advertised_icon_src("https://mcp.acme.example/assets/logo.png", server)
            == "https://mcp.acme.example/assets/logo.png"
        )
        assert (
            sanitize_advertised_icon_src("/assets/logo.png", server)
            == "https://mcp.acme.example/assets/logo.png"
        )

    def test_rejects_cross_origin_http_private_and_stdio_remote_urls(self):
        server = "https://mcp.acme.example/v1/mcp"
        assert sanitize_advertised_icon_src("https://evil.example/logo.png", server) is None
        assert sanitize_advertised_icon_src("https://169.254.169.254/latest", server) is None
        assert sanitize_advertised_icon_src("http://mcp.acme.example/logo.png", server) is None
        assert sanitize_advertised_icon_src("https://user:pass@mcp.acme.example/logo.png", server) is None
        assert sanitize_advertised_icon_src("https://mcp.acme.example/logo.png", None) is None


class TestExtractServerIcons:
    def test_extracts_light_and_dark_from_object_or_dict(self):
        light = f"data:image/png;base64,{_b64('light')}"
        dark = f"data:image/png;base64,{_b64('dark')}"
        init_obj = SimpleNamespace(
            serverInfo=SimpleNamespace(
                icons=[
                    SimpleNamespace(src=dark, theme="dark"),
                    SimpleNamespace(src=light, theme="light"),
                ]
            )
        )
        assert extract_server_icons(init_obj) == (light, dark)

        init_dict = {"serverInfo": {"icons": [{"src": "/icon.png"}]}}
        assert extract_server_icons(init_dict, "https://mcp.acme.example/mcp") == (
            "https://mcp.acme.example/icon.png",
            None,
        )

    def test_skips_unsafe_icons_and_uses_next_valid_one(self):
        good = f"data:image/png;base64,{_b64('good')}"
        init_dict = {
            "serverInfo": {
                "icons": [
                    {"src": "https://other.example/leak.png", "theme": "light"},
                    {"src": good},
                ]
            }
        }
        assert extract_server_icons(init_dict, "https://mcp.acme.example/mcp") == (good, None)
