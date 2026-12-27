"""Window-only gestures must never fall back to desktop coordinates or split a hold."""
import pytest

from tools import context
from tools.computer_use import cua_backend_driver, cua_backend_held
from tools.computer_use.backend import ActionResult
from tools.computer_use.cua_backend import CuaDriverBackend, _CuaDriverSession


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


BENT, STRAIGHT = [[4, 6], [8, 9], [12, 6]], [[4, 6], [8, 6], [12, 6]]
WINDOW = {"pid": 37, "window_id": 29}


@pytest.fixture
def folded(monkeypatch):
    """A backend on managed cua-driver 0.87.0 on local X11, where only the older driver has press, move and release."""
    monkeypatch.delenv("HERMES_CUA_DRIVER_CMD", raising=False)
    for name in cua_backend_held._POLICY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cua_backend_driver, "legacy_gesture_driver", lambda: "/pinned/old-driver", raising=False)
    monkeypatch.setattr(CuaDriverBackend, "_local_x11", lambda self: {"DISPLAY": ":7"})
    calls, size, down = [], {"main": (520, 360), "helper": (520, 360)}, {}

    def start(session):
        session._started = True
        if session._driver_cmd:
            calls.append(("helper", "start", {}))
            for tool in ("mouse_button_down", "mouse_drag", "mouse_button_up"):
                session._capabilities[tool] = set()
                session._tool_schemas[tool] = {"properties": {
                    key: {} for key in "pid window_id x y steps duration_ms session".split()}}

    def call_tool(session, name, args, timeout=30.0):
        who = "helper" if session._driver_cmd else "main"
        calls.append((who, name, args))
        if name in down:
            return {"data": "Connection closed", "images": [], "isError": True, "structuredContent": None}
        width, height = size[who]
        return {"data": "", "images": [], "isError": False, "structuredContent": {
            **WINDOW, "screenshot_width": width, "screenshot_height": height, "window_bounds": {"width": 520, "height": 360}}}

    monkeypatch.setattr(_CuaDriverSession, "start", start)
    monkeypatch.setattr(_CuaDriverSession, "call_tool", call_tool)
    backend = CuaDriverBackend()
    backend._session.driver_version, backend._session._capabilities["drag"] = "0.87.0", set()
    backend._session._tool_schemas["drag"] = {"properties": {
                    key: {} for key in "pid window_id from_x from_y to_x to_y session delivery_mode".split()}}
    backend._session.pixel_frames[29] = (37, 520, 360, 520, 360)
    backend._set_active_target(dict(WINDOW))
    return backend, calls, size, down


def _input(calls):
    return [(who, name) for who, name, _ in calls if name.startswith(("mouse_", "drag"))]


@pytest.mark.parametrize("path", [BENT, STRAIGHT], ids=["bent", "straight"])
def test_one_older_driver_holds_every_path_and_stops_with_the_session(folded, path):
    backend, calls, _, _ = folded
    assert backend.drag_path(path, lambda: None).ok and backend.drag_path(path, lambda: None).ok
    hold = [("helper", "mouse_button_down"), *[("helper", "mouse_drag")] * 2, ("helper", "mouse_button_up")]
    assert _input(calls) == hold * 2 and [name for _, name, _ in calls].count("start") == 1
    assert [[a["x"], a["y"]] for _, name, a in calls if name in ("mouse_button_down", "mouse_drag")] == path * 2
    helper = backend._held_helper
    backend.stop()
    assert backend._held_helper is None and not helper._session._started


def _offline():
    raise RuntimeError("offline")


_UNTRUSTED = {
    "resized": lambda b, size, mp: size.update(main=(560, 400)),
    "scaled": lambda b, size, mp: size.update(helper=(300, 208)),
    "unseen": lambda b, size, mp: b._session.pixel_frames.clear(),
    "policy": lambda b, size, mp: mp.setenv("CUA_DRIVER_POLICY_FILE", "/etc/policy.yaml"),
    "manifest": lambda b, size, mp: setattr(b, "_embedded_daemon", type("Bounded", (), {"manifest_applies": True})()),
    "missing": lambda b, size, mp: mp.setattr(cua_backend_driver, "legacy_gesture_driver", _offline),
}


@pytest.mark.parametrize("setup", _UNTRUSTED.values(), ids=_UNTRUSTED)
def test_nothing_is_drawn_when_the_older_driver_cannot_be_trusted_with_it(folded, monkeypatch, setup):
    backend, calls, size, _ = folded
    setup(backend, size, monkeypatch)
    result = backend.drag_path(STRAIGHT, lambda: None)
    assert not result.ok and result.code and "No input was sent" in result.message and _input(calls) == []


def test_a_chosen_driver_is_never_supplemented(folded, monkeypatch):
    backend, calls, _, _ = folded
    monkeypatch.setenv("HERMES_CUA_DRIVER_CMD", "/my/driver")
    assert backend.drag_path(BENT, lambda: None).code == "drag_path_unsupported" and calls == []


def test_a_cut_off_or_lost_hold_is_released_never_replayed_and_not_reused(folded):
    backend, calls, _, down = folded
    try:
        def stop_midway():
            if _input(calls)[-1:] == [("helper", "mouse_drag")]:
                context.set_interrupt(True)
        with pytest.raises(RuntimeError, match="Interrupted"):
            backend.drag_path(BENT, stop_midway)
    finally:
        context.set_interrupt(False)
    assert _input(calls) == [("helper", "mouse_button_down"), ("helper", "mouse_drag"), ("helper", "mouse_button_up")]
    assert backend._held_helper is None
    calls.clear()
    down["mouse_drag"] = True
    result = backend.drag_path(BENT, lambda: None)
    assert (result.ok, result.code) == (False, "transport_outcome_unknown") and backend._held_helper is None
    assert _input(calls) == [("helper", "mouse_button_down"), ("helper", "mouse_drag"), ("helper", "mouse_button_up")]
