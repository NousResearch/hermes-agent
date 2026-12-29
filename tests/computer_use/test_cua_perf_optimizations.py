"""Tests for computer_use capture and input latency optimizations."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from tools.computer_use.cua_backend import CuaDriverBackend
from tools.computer_use.cua_backend_capture import _gws_is_empty


def _make_backend_with_schemas() -> tuple[CuaDriverBackend, list[tuple[str, dict[str, Any]]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    backend = CuaDriverBackend()
    backend._session._started = True
    backend._session._tool_schemas = {
        "get_window_state": {
            "properties": {
                "pid": {"type": "integer"},
                "window_id": {"type": "integer"},
                "session": {"type": "string"},
                "max_elements": {"type": "integer"},
                "tree_format": {"type": "string", "enum": ["markdown", "elements"]},
                "include_screenshot": {"type": "boolean"},
                "screenshot_format": {"type": "string", "enum": ["png", "jpeg"]},
                "screenshot_quality": {"type": "integer"},
                "max_image_dimension": {"type": "integer"},
            }
        },
        "press_key": {
            "properties": {
                "key": {"type": "string"},
                "window_id": {"type": "integer"},
                "session": {"type": "string"},
                "post_action_wait": {"type": "string", "enum": ["none", "fast", "default"]},
            }
        },
    }

    def fake_call_tool(name: str, args: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        calls.append((name, dict(args)))
        if name == "list_windows":
            return {
                "data": "",
                "images": [],
                "isError": False,
                "structuredContent": {
                    "windows": [
                        {"app_name": "Calculator", "pid": 42, "window_id": 77, "is_on_screen": True, "title": "Calc", "z_index": 1}
                    ]
                },
            }
        if name == "get_window_state":
            return {
                "data": "",
                "images": [],
                "isError": False,
                "structuredContent": {
                    "pid": 42,
                    "window_id": 77,
                    "snapshot_id": "s1",
                    "element_count": 0,
                    "elements": [],
                },
            }
        return {"data": "ok", "images": [], "structuredContent": {"ok": True}, "isError": False}

    backend._session.call_tool = fake_call_tool
    return backend, calls


def test_ax_capture_omits_screenshot_and_skips_false_cli_refetch():
    backend, calls = _make_backend_with_schemas()
    cap = backend.capture(mode="ax", pid=42, window_id=77)
    assert cap.mode == "ax"
    gws_calls = [args for name, args in calls if name == "get_window_state"]
    assert len(gws_calls) == 1
    assert gws_calls[0]["include_screenshot"] is False
    assert "screenshot_format" not in gws_calls[0]
    assert _gws_is_empty({"structuredContent": {"snapshot_id": "s1", "elements": []}}) is False


def test_som_capture_requests_jpeg_and_max_dimension_by_default():
    backend, calls = _make_backend_with_schemas()
    with patch("tools.computer_use.cua_backend._computer_use_cfg", return_value={"max_image_dimension": 1152}):
        backend.capture(mode="som", pid=42, window_id=77)
    gws_calls = [args for name, args in calls if name == "get_window_state"]
    assert len(gws_calls) == 1
    assert gws_calls[0].get("include_screenshot") is not False
    assert gws_calls[0]["screenshot_format"] == "jpeg"
    assert gws_calls[0]["screenshot_quality"] == 75
    assert gws_calls[0]["max_image_dimension"] == 1152


def test_input_actions_inject_post_action_wait_none_unless_default():
    backend, calls = _make_backend_with_schemas()
    backend._active_pid = 42
    backend._active_window_id = 77

    assert backend.key("return").ok is True
    assert calls[-1][0] == "press_key"
    assert calls[-1][1]["post_action_wait"] == "none"

    with patch("tools.computer_use.cua_backend._computer_use_cfg", return_value={"post_action_wait": "default"}):
        assert backend.key("return").ok is True
        assert "post_action_wait" not in calls[-1][1]


def test_list_apps_uses_short_ttl_cache_and_refreshes_on_miss():
    backend, calls = _make_backend_with_schemas()
    app_batches = [
        [{"name": "Safari", "bundle_id": "com.apple.Safari", "pid": 10, "running": True}],
        [
            {"name": "Safari", "bundle_id": "com.apple.Safari", "pid": 10, "running": True},
            {"name": "Calculator", "bundle_id": "com.apple.calculator", "pid": 42, "running": True},
        ],
    ]
    idx = 0

    def fake_call_tool(name: str, args: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        nonlocal idx
        calls.append((name, dict(args)))
        if name == "list_apps":
            batch = app_batches[min(idx, len(app_batches) - 1)]
            idx += 1
            return {"data": "", "images": [], "isError": False, "structuredContent": {"apps": batch}}
        return {"data": "", "images": [], "isError": False, "structuredContent": {}}

    backend._session.call_tool = fake_call_tool

    # First two direct calls hit the 10s cache
    assert len(backend.list_apps()) == 1
    assert len(backend.list_apps()) == 1
    assert sum(1 for n, _ in calls if n == "list_apps") == 1

    # Substring/bundle lookup for a newly opened app refreshes once on cache miss
    matched = backend._match_windows_for_app(
        [{"app_name": "计算器", "pid": 42, "window_id": 77, "off_screen": False, "title": "Calc", "z_index": 1}],
        "com.apple.calculator",
    )
    assert len(matched) == 1 and matched[0]["pid"] == 42
    assert sum(1 for n, _ in calls if n == "list_apps") == 2
