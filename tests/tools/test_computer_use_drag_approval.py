"""The drag a person approves is the drag the cua-driver backend sends: element 0 is a real element, and a mixed
element/coordinate pair is delivered by coordinates (``CuaDriverBackend.drag`` uses elements only when both are set)."""
import pytest

from tools.computer_use import tool
from tools.computer_use.cua_backend import CuaDriverBackend


class _Driver:
    """A cua-driver session whose ``drag`` takes elements itself: records every call, answers ok."""

    def __init__(self):
        self.calls = []

    def supports_input_property(self, name, prop):
        return name == "drag" and prop in ("from_element", "to_element")

    def supports_capability(self, cap, tool=None):
        return False

    def call_tool(self, name, args):
        self.calls.append((name, dict(args)))
        return {"data": "ok", "images": [], "structuredContent": None, "isError": False}


_XY = {"from_coordinate": [10, 10], "to_coordinate": [800, 500]}
_CASES = {
    "elements": {"from_element": 3, "to_element": 5},
    "element 0 source": {"from_element": 0, "to_element": 5},
    "element 0 target": {"from_element": 5, "to_element": 0},
    "element 0 both, coordinates too": {"from_element": 0, "to_element": 0, **_XY},
    "source element only, coordinates": {"from_element": 3, **_XY},
    "target element only, coordinates": {"to_element": 5, **_XY},
    "coordinates": dict(_XY),
}


@pytest.mark.parametrize("batched", [False, True], ids=["drag", "run_steps"])
@pytest.mark.parametrize("args", _CASES.values(), ids=_CASES.keys())
def test_approval_names_the_endpoints_the_backend_sends(args, batched, monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    shown = []
    tool.set_approval_callback(lambda command, description, **kw: (shown.append(command), "once")[1])
    try:
        call = ("run_steps", {"action": "run_steps", "steps": [{"action": "drag", **args}]}) if batched else ("drag", dict(args))
        assert tool._preflight(*call) is None
    finally:
        tool.set_approval_callback(None)
    backend = CuaDriverBackend()
    backend._session = driver = _Driver()
    backend._active_pid, backend._active_window_id = 111, 222
    assert tool._dispatch(backend, "drag", dict(args))
    [(tool_name, sent)] = driver.calls
    assert tool_name == "drag"
    endpoints = ((sent["from_element"], sent["to_element"]) if "from_element" in sent
                 else ([sent["from_x"], sent["from_y"]], [sent["to_x"], sent["to_y"]]))
    assert shown == [f"computer_use: drag {endpoints[0]} → {endpoints[1]}"]


_DRAG, _CLICK = {"from_element": 3, "to_element": 5}, {"coordinate": [5, 6]}


@pytest.mark.parametrize("batched", [False, True], ids=["single", "run_steps"])
@pytest.mark.parametrize("action, args, shown", [
    ("drag", {**_DRAG, "button": "left", "modifiers": []}, "drag 3 → 5"),
    ("drag", {**_DRAG, "button": "right", "modifiers": ["ctrl", "alt"]}, "drag 3 → 5 with the right button holding 'ctrl+alt'"),
    ("click", _CLICK, "click at (5, 6)"),
    ("click", {**_CLICK, "button": "middle"}, "click at (5, 6) with the middle button"),
    ("double_click", {**_CLICK, "modifiers": ["shift"]}, "double_click at (5, 6) holding 'shift'"),
    ("right_click", {**_CLICK, "button": "left"}, "right_click at (5, 6)"),  # the action's own button wins, as in dispatch
])
def test_approval_names_a_button_or_held_key_that_is_not_plain_left(action, args, shown, batched, monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    asked = []
    tool.set_approval_callback(lambda command, description, **kw: (asked.append(command), "once")[1])
    fg = {"delivery_mode": "foreground"}
    try:
        assert tool._preflight(*(("run_steps", {"steps": [{"action": action, **args}], **fg}) if batched
                                 else (action, {**args, **fg}))) is None
    finally:
        tool.set_approval_callback(None)
    assert asked == [f"computer_use: {shown} [FOREGROUND — briefly raises the window / changes focus]"]
