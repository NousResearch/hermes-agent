"""Window-only gestures must never fall back to desktop coordinates or split a hold."""
import pytest

from tools.computer_use.backend import ActionResult
from tools.computer_use.cua_backend import CuaDriverBackend


class Recorder(CuaDriverBackend):
    def __init__(self):
        super().__init__()
        self.calls = []
        self._set_active_target({"pid": 37, "window_id": 29})
        for name, keys in {
            "mouse_button_down": "pid window_id x y",
            "mouse_drag": "pid window_id x y steps duration_ms",
            "mouse_button_up": "pid window_id",
            "move_cursor": "target x y",
        }.items():
            self._session._capabilities[name] = set()
            self._session._tool_schemas[name] = {"properties": {k: {} for k in [*keys.split(), "session"]}}

    def _action(self, name, args):
        self.calls.append((name, args))
        return ActionResult(ok=True, action=name)


def test_single_hold_and_window_scoped_hover():
    b = Recorder()
    points = [[4, 6], [8, 9], [12, 6]]
    assert b.move_cursor(4, 6).ok
    assert b.drag_path(points, lambda: None).ok
    target = {"pid": 37, "window_id": 29}
    assert b.calls == [
        ("move_cursor", dict(target=dict(kind="window", **target), x=4, y=6)),
        ("mouse_button_down", dict(target, x=4, y=6)),
        ("mouse_drag", dict(target, x=8, y=9, steps=1, duration_ms=6)),
        ("mouse_drag", dict(target, x=12, y=6, steps=1, duration_ms=6)),
        ("mouse_button_up", target),
    ]


def test_preflight_release_and_fence_interruption():
    b = Recorder()
    points = [[3, 1], [7, 5], [9, 3]]
    schema = b._session._tool_schemas.pop("mouse_button_up")
    assert not b.drag_path(points, lambda: None).ok
    assert not b.calls
    b._session._tool_schemas["mouse_button_up"] = schema

    def fence():
        if len(b.calls) == 2:
            b._set_active_target({"pid": 37, "window_id": 30})
            raise RuntimeError("window changed")

    with pytest.raises(RuntimeError, match="window changed"):
        b.drag_path(points, fence)
    assert [name for name, _ in b.calls] == ["mouse_button_down", "mouse_drag", "mouse_button_up"]
    assert b.calls[-1][1] == {"pid": 37, "window_id": 29}


def test_window_hover_and_one_fenced_drag_respect_live_path_limits():
    b = Recorder()
    session = b._session
    session._capabilities.update(hover=set(), drag=set())
    session._tool_schemas["hover"] = session._tool_schemas.pop("move_cursor")
    session._tool_schemas["drag"] = {"properties": {
        "pid": {}, "window_id": {}, "session": {},
        "path": {"type": "array", "minItems": 2, "maxItems": 400, "items": {
            "type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}},
    }}
    path = [[i, 5] for i in range(400)]
    assert b.move_cursor(1, 5).ok
    assert b.drag_path(path, lambda: b.calls.append("fence")).ok
    assert b.calls == [
        ("hover", {"target": {"kind": "window", "pid": 37, "window_id": 29}, "x": 1, "y": 5}),
        "fence", ("drag", {"pid": 37, "window_id": 29, "path": path}),
    ]
    b.calls.clear()
    for bad in (path + [[1, 2]], [[1], [2, 3]]):
        assert not b.drag_path(bad, lambda: pytest.fail("invalid gesture")).ok
    session._tool_schemas["hover"]["properties"]["target"] = {"const": {"kind": "desktop"}}
    assert not b.move_cursor(1, 5).ok
    assert b.calls == []
