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


def _make_desktop_backend(accept_desktop=True, accept_delivery_mode=True):
    b = Recorder()
    props = {"target": {"type": "object"}, "x": {"type": "integer"}, "y": {"type": "integer"}, "session": {}}
    if accept_delivery_mode:
        props["delivery_mode"] = {"enum": ["background", "foreground"]}
    # supports_input_value validates with jsonschema against the property schema
    target_schema = ({"type": "object", "properties": {"kind": {"enum": ["window", "desktop"]}}, "required": ["kind"]}
                     if accept_desktop else
                     {"type": "object", "properties": {"kind": {"const": "window"}}, "required": ["kind"]})
    props["target"] = target_schema
    b._session._tool_schemas["move_cursor"] = {"type": "object", "properties": props}
    return b


def test_point_window_scope_reuses_window_hover_path():
    b = Recorder()
    b._session._tool_schemas["move_cursor"] = {"type": "object", "properties": {
        "target": {"type": "object"}, "x": {}, "y": {}, "session": {}}}
    # Window hover path checks supports_input_value(target, window_dict); allow any object here via patched session check
    b._session.supports_input_value = lambda tool, prop, val: prop == "target" and val == {"kind": "window", "pid": 37, "window_id": 29}
    res = b.point(x=12, y=34, scope="window")
    assert res.ok
    assert b.calls == [("move_cursor", {"target": {"kind": "window", "pid": 37, "window_id": 29}, "x": 12, "y": 34})]


def test_point_desktop_scope_verifies_payload_and_never_sends_window_target():
    b = _make_desktop_backend(accept_desktop=True)
    res = b.point(x=640, y=360, scope="desktop")
    assert res.ok
    [(name, sent)] = b.calls
    assert name == "move_cursor"
    assert sent["target"] == {"kind": "desktop"} and sent["x"] == 640 and sent["y"] == 360
    assert sent.get("delivery_mode") == "foreground"


def test_point_desktop_scope_fails_closed_when_driver_schema_lacks_desktop_target():
    b = _make_desktop_backend(accept_desktop=False)
    res = b.point(x=640, y=360, scope="desktop")
    assert not res.ok and res.code == "unsupported_action"
    assert b.calls == []


def test_base_backend_point_default_is_non_abstract_unsupported():
    from tests.computer_use_fakes import NoopBackend
    b = NoopBackend()  # implements previous contract, does not override point
    res = b.point(x=1, y=2)
    assert not res.ok and res.code == "unsupported_action"


def test_compact_schema_preserves_point_scope_guidance(monkeypatch):
    from tools.computer_use import schema as s
    monkeypatch.setattr(s, "available", lambda: True)
    monkeypatch.setattr(s, "configured_backend_name", lambda: s.DEFAULT_BACKEND)
    compact = s.program_schema()["parameters"]["properties"]
    assert "point" in compact["action"]["enum"]
    assert "scope" in compact
    assert "physical OS pointer" in compact["scope"]["description"]
