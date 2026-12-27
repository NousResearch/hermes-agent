"""A capture_after frame shows the window that received the input, even when the driver reconnects during it."""
import json
from unittest.mock import MagicMock

import pytest

from tools.computer_use import tool
from tools.computer_use.cua_backend import CuaDriverBackend

NOTES = {"app_name": "Notes", "pid": 100, "window_id": 11, "title": "Draft", "z_index": 1, "is_on_screen": True}
BANK = {"app_name": "Bank", "pid": 200, "window_id": 22, "title": "Accounts", "z_index": 9, "is_on_screen": True}


@pytest.mark.parametrize("reconnect", [False, True])
def test_follow_up_frame_and_next_input_stay_on_the_input_window(monkeypatch, reconnect):
    monkeypatch.setattr(tool, "_capture_after_mode", lambda: "ax")
    backend, sent = CuaDriverBackend(), []
    backend._session = MagicMock()

    def call_tool(name, args, timeout=30.0):
        sent.append((name, args.get("window_id")))
        if name == "type_text" and reconnect and sum(n == name for n, _ in sent) == 1:
            backend._handle_transport_reset()
        window = next((w for w in (NOTES, BANK) if w["window_id"] == args.get("window_id")), {})
        return {"data": "", "images": [], "isError": False, "structuredContent": {
            "windows": [NOTES, BANK], "window_title": window.get("title"),
            "elements": [{"element_index": 1, "role": "AXButton", "label": "x"}]}}

    backend._session.call_tool = call_tool
    backend.capture(mode="ax", pid=100, window_id=11, app="Notes")
    out = json.loads(tool._dispatch(backend, "type", {"text": "a", "capture_after": True}))
    tool._dispatch(backend, "type", {"text": "b"})

    assert out["window_title"] == "Draft"
    assert [w for name, w in sent if name == "type_text"] == [11, 11]
    assert backend.input_target() == {"app": "Notes", "pid": 100, "window_id": 11}


def test_failed_window_listing_keeps_the_frame_on_the_bound_window(monkeypatch):
    monkeypatch.setattr(tool, "_capture_after_mode", lambda: "ax")
    backend, captured = CuaDriverBackend(), []
    backend._session = MagicMock()

    def call_tool(name, args, timeout=30.0):
        if name == "list_windows" and captured:
            return {"data": "listing failed", "images": [], "isError": True}
        if name == "get_window_state":
            captured.append(args["window_id"])
        return {"data": "", "images": [], "isError": False, "structuredContent": {
            "windows": [BANK, NOTES], "elements": [{"element_index": 1, "role": "AXButton", "label": "x"}]}}

    backend._session.call_tool = call_tool
    backend.capture(mode="ax", pid=100, window_id=11, app="Notes")
    out = json.loads(tool._dispatch(backend, "wait", {"seconds": 0, "capture_after": True}))

    assert out["ok"] and "observation_error" not in out
    assert captured == [11, 11]
    assert backend.input_target() == {"app": "Notes", "pid": 100, "window_id": 11}


@pytest.mark.parametrize("target", [{"app": "Notes"}, {}, {"pid": 100, "window_id": 11}], ids=["app", "frontmost", "exact"])
def test_a_capture_lists_windows_once_and_before_its_frame(target):
    backend, calls = CuaDriverBackend(), []
    backend._session = MagicMock()

    def call_tool(name, args, timeout=30.0):
        calls.append(name)
        return {"data": "", "images": [], "isError": False, "structuredContent": {
            "windows": [NOTES], "elements": [{"element_index": 1, "role": "AXButton", "label": "x"}]}}

    backend._session.call_tool = call_tool
    tool._dispatch(backend, "capture", {"mode": "ax", **target})
    assert calls == ["list_windows", "get_window_state"]
    assert tool.lookup(backend.notebook.windows, backend.notebook.target)["title"] == "Draft"
