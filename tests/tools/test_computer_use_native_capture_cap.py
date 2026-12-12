"""Tests for native multimodal capture dimension capping in computer_use."""

from __future__ import annotations

import base64
from io import BytesIO
from unittest.mock import patch

from PIL import Image


def _png_b64(width: int, height: int) -> str:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(32, 64, 128)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_capture(width: int, height: int):
    from tools.computer_use.backend import CaptureResult, UIElement

    b64 = _png_b64(width, height)
    raw = base64.b64decode(b64, validate=False)
    return CaptureResult(
        mode="vision",
        width=width,
        height=height,
        png_b64=b64,
        elements=[UIElement(index=0, role="AXButton", label="OK", bounds=(10, 20, 80, 30))],
        app="Finder",
        window_title="Test",
        png_bytes_len=len(raw),
    )


def test_native_capture_within_limit_is_unmodified():
    from tools.computer_use import tool as cu_tool

    cap = _make_capture(1920, 1080)
    with patch("hermes_cli.config.load_config_readonly", return_value={}), \
            patch.object(cu_tool, "_should_route_through_aux_vision", return_value=False):
        resp = cu_tool._capture_response(cap)

    assert resp["_multimodal"] is True
    assert resp["meta"]["width"] == 1920
    assert resp["meta"]["height"] == 1080
    assert "native_width" not in resp["meta"]
    assert "native_height" not in resp["meta"]
    assert "downscaled" not in resp["text_summary"]
    assert resp["content"][1]["image_url"]["url"].endswith(cap.png_b64)


def test_native_capture_over_limit_downscales_with_scale_note():
    from tools.computer_use import tool as cu_tool

    cap = _make_capture(3840, 2160)
    with patch("hermes_cli.config.load_config_readonly", return_value={}), \
            patch.object(cu_tool, "_should_route_through_aux_vision", return_value=False):
        resp = cu_tool._capture_response(cap)

    assert resp["_multimodal"] is True
    assert resp["meta"]["width"] == 1920
    assert resp["meta"]["height"] == 1080
    assert resp["meta"]["native_width"] == 3840
    assert resp["meta"]["native_height"] == 2160
    assert "downscaled from 3840x2160 to 1920x1080" in resp["text_summary"]
    assert "multiply any coordinates you report by 2.00" in resp["text_summary"]
    assert resp["content"][0]["text"] == resp["text_summary"]


def test_native_capture_config_override_clamps_bounds():
    from tools.computer_use import tool as cu_tool

    with patch("hermes_cli.config.load_config_readonly", return_value={"computer_use": {"max_native_capture_dim": 5000}}):
        assert cu_tool._resolve_native_capture_max_dim() == 2000

    with patch("hermes_cli.config.load_config_readonly", return_value={"computer_use": {"max_native_capture_dim": 100}}):
        assert cu_tool._resolve_native_capture_max_dim() == 1920

    with patch("hermes_cli.config.load_config_readonly", return_value={"computer_use": {"max_native_capture_dim": True}}):
        assert cu_tool._resolve_native_capture_max_dim() == 1920

    with patch("hermes_cli.config.load_config_readonly", return_value={"computer_use": {"max_native_capture_dim": 1024}}):
        assert cu_tool._resolve_native_capture_max_dim() == 1024
