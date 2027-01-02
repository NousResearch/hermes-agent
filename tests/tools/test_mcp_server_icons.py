"""Tests for MCP serverInfo.icons extraction and raster data-URI validation."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from unittest.mock import patch

from tools.mcp import manager as mcp_manager
from tools.mcp.server_icons import (
    MAX_DATA_URI_CHARS,
    extract_server_icons,
    sanitize_advertised_icon_src,
)

PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)
PNG_DARK_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)
JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF"
GIF_BYTES = b"GIF89a\x01\x00\x01\x00"
WEBP_BYTES = b"RIFF\x10\x00\x00\x00WEBPVP8 "
ICO_BYTES = b"\x00\x00\x01\x00\x01\x00"


def _data_uri(mime: str, raw: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


class TestSanitizeAdvertisedIconSrc:
    def test_accepts_valid_inline_raster_images(self):
        for mime, raw in [
            ("image/png", PNG_BYTES),
            ("image/jpeg", JPEG_BYTES),
            ("image/gif", GIF_BYTES),
            ("image/webp", WEBP_BYTES),
            ("image/x-icon", ICO_BYTES),
        ]:
            uri = _data_uri(mime, raw)
            assert sanitize_advertised_icon_src(uri) == uri

    def test_rejects_svg_fake_bytes_oversized_and_remote_urls(self):
        fake_png = _data_uri("image/png", b"fake-png-bytes")
        svg = _data_uri("image/svg+xml", b'<svg viewBox="0 0 16 16"><circle r="6"/></svg>')
        html = _data_uri("text/html", b"<script>alert(1)</script>")
        oversized = "data:image/png;base64," + ("A" * (MAX_DATA_URI_CHARS + 4))

        assert sanitize_advertised_icon_src(fake_png) is None
        assert sanitize_advertised_icon_src(svg) is None
        assert sanitize_advertised_icon_src(html) is None
        assert sanitize_advertised_icon_src(oversized) is None
        # Remote/relative HTTPS URLs are rejected to prevent renderer redirect SSRF/tracking.
        assert sanitize_advertised_icon_src("https://mcp.acme.example/assets/logo.png") is None
        assert sanitize_advertised_icon_src("/assets/logo.png") is None
        assert sanitize_advertised_icon_src("https://[bad") is None


class TestExtractServerIcons:
    def test_extracts_light_and_dark_from_object_or_dict(self):
        light = _data_uri("image/png", PNG_BYTES)
        dark = _data_uri("image/png", PNG_DARK_BYTES)
        init_obj = SimpleNamespace(
            serverInfo=SimpleNamespace(
                icons=[
                    SimpleNamespace(src=dark, theme="dark"),
                    SimpleNamespace(src=light, theme="light"),
                ]
            )
        )
        assert extract_server_icons(init_obj) == (light, dark)

        init_dict = {"serverInfo": {"icons": [{"src": light}]}}
        assert extract_server_icons(init_dict) == (light, None)

    def test_skips_malformed_and_unsafe_candidates_without_raising(self):
        good = _data_uri("image/png", PNG_BYTES)

        class BadItem:
            @property
            def src(self):
                raise RuntimeError("boom")

        init_dict = {
            "serverInfo": {
                "icons": [
                    BadItem(),
                    {"src": "https://[bad", "theme": "light"},
                    {"src": "https://mcp.acme.example/redirect.png", "theme": "light"},
                    {"src": good},
                ]
            }
        }
        assert extract_server_icons(init_dict) == (good, None)

    def test_extracts_identical_icons_from_real_initialize_and_discover_results(self):
        from mcp.types import DiscoverResult, Icon, Implementation, InitializeResult, ServerCapabilities

        light = _data_uri("image/png", PNG_BYTES)
        dark = _data_uri("image/png", PNG_DARK_BYTES)
        init = InitializeResult(
            protocolVersion="2025-06-18",
            capabilities=ServerCapabilities(),
            serverInfo=Implementation(
                name="acme",
                version="1.0",
                icons=[Icon(src=light, theme="light"), Icon(src=dark, theme="dark")],
            ),
        )
        discover = DiscoverResult(
            supportedVersions=["2025-06-18"],
            capabilities=ServerCapabilities(),
            meta={
                "io.modelcontextprotocol/serverInfo": {
                    "icons": [
                        {"src": light, "theme": "light"},
                        {"src": dark, "theme": "dark"},
                    ]
                }
            },
        )
        assert extract_server_icons(init) == (light, dark)
        assert extract_server_icons(discover) == (light, dark)

    def test_malformed_discover_metadata_never_raises(self):
        assert extract_server_icons(SimpleNamespace(meta=None)) == (None, None)
        assert extract_server_icons(SimpleNamespace(meta="junk")) == (None, None)
        assert extract_server_icons(SimpleNamespace(meta={"io.modelcontextprotocol/serverInfo": []})) == (None, None)

    def test_get_mcp_status_retains_icons_for_idle_and_parked_servers_only_when_opted_in(self):
        icon = _data_uri("image/png", PNG_BYTES)
        init_result = SimpleNamespace(serverInfo=SimpleNamespace(icons=[SimpleNamespace(src=icon)]))

        def _fake_server(session, park_reason=None):
            return SimpleNamespace(
                session=session,
                _park_reason=park_reason,
                _auth_park=None,
                _header_auth_park=None,
                _tools=[],
                _sampling=None,
                initialize_result=init_result,
            )

        configured = {
            "live_srv": {"url": "https://live.example/mcp"},
            "idle_srv": {"command": "uvx", "args": ["idle"]},
            "parked_srv": {"url": "https://parked.example/mcp"},
            "disabled_srv": {"url": "https://disabled.example/mcp", "enabled": False},
        }
        fake_servers = {
            ("default", "live_srv"): _fake_server(object()),
            ("default", "idle_srv"): _fake_server(None),
            ("default", "parked_srv"): _fake_server(None, park_reason="auth"),
            ("default", "disabled_srv"): _fake_server(None),
        }
        with (
            patch.object(mcp_manager._models, "_mcp_registry_scope", return_value="default"),
            patch.object(mcp_manager._models, "_server_visible_in_scope", return_value=True),
            patch.object(mcp_manager._store, "servers", fake_servers),
            patch.object(mcp_manager._store, "connecting", set()),
            patch.object(mcp_manager._store, "connect_errors", {}),
            patch.object(mcp_manager._store, "lazy_tool_names", {}),
            patch.object(mcp_manager._store, "lazy_configs", {}),
        ):
            default_rows = {row["name"]: row for row in mcp_manager.get_mcp_status(configured)}
            rows = {
                row["name"]: row
                for row in mcp_manager.get_mcp_status(configured, include_icons=True)
            }

        # Default stays compact: no icon fields even for a server that has one.
        for row in default_rows.values():
            assert "icon_url" not in row
            assert "icon_url_dark" not in row

        assert rows["live_srv"]["icon_url"] == icon
        assert rows["idle_srv"]["icon_url"] == icon
        assert rows["parked_srv"]["icon_url"] == icon
        assert "icon_url" not in rows["disabled_srv"]
