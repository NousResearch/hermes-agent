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
