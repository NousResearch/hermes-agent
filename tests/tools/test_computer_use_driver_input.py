"""Input reaches the driver as the gesture that was asked for, in the words its own strict schema accepts, or not at all."""
import pytest

from tools.computer_use import tool
from tools.computer_use.cua_backend import CuaDriverBackend

_POINTER = ("pid", "window_id", "x", "y", "element_token", "session", "delivery_mode")
_PINNED = {  # cua-driver 0.82.1
    "click": (*_POINTER, "button", "modifier"),
    "double_click": _POINTER,
    "drag": ("pid", "window_id", "from_x", "from_y", "to_x", "to_y", "button", "modifier", "session", "delivery_mode"),
    "hotkey": ("pid", "window_id", "keys", "session", "delivery_mode"),
    "press_key": ("pid", "window_id", "key", "session", "delivery_mode"),
}

_FOLDED = {  # cua-driver 0.87.0
    "click": (*_PINNED["click"], "count"),
    "drag": _PINNED["drag"],
    "press_key": (*_PINNED["press_key"], "modifiers"),
    "hover": ("target", "x", "y", "session"),
}


@pytest.fixture
def driver(monkeypatch):
    """A backend on a strict driver: an argument outside *schemas* fails the action, as the real one does."""
    def build(schemas=_PINNED, read=None):
        backend, sent = CuaDriverBackend(), []
        backend._set_active_target({"pid": 41, "window_id": 12})
        backend._session._tool_schemas = {name: {"properties": {p: {} for p in props}} for name, props in schemas.items()}
        monkeypatch.setattr(backend._session, "_has_tool", schemas.__contains__)

        def call_tool(name, args, **_):
            if name == "get_window_state":
                return {"data": "", "images": [], "isError": False, "structuredContent": read()}
            unknown = args.keys() - set(schemas[name])
            sent.append((name, {k: v for k, v in args.items() if k not in ("pid", "window_id", "session")}))
            return {"data": f"unknown {unknown}" if unknown else "ok", "images": [], "structuredContent": None, "isError": bool(unknown)}

        monkeypatch.setattr(backend._session, "call_tool", call_tool)
        return backend, sent
    return build


@pytest.mark.parametrize("keys, name, expected", [
    ("alt+Tab", "hotkey", {"keys": ["alt", "tab"]}), ("Ctrl-Option-n", "hotkey", {"keys": ["ctrl", "alt", "n"]}),
    ("command+s", "hotkey", {"keys": ["cmd", "s"]}), ("Tab", "press_key", {"key": "tab"}),
])
def test_alt_is_sent_under_the_one_name_every_driver_accepts(driver, keys, name, expected):
    backend, sent = driver()
    assert backend.key(keys).ok and backend.click(x=5, y=5, modifiers=["option", "shift"]).ok
    assert sent == [(name, expected), ("click", {"x": 5, "y": 5, "button": "left", "modifier": ["alt", "shift"]})]


@pytest.mark.parametrize("mode", [{}, {"delivery_mode": "foreground"}], ids=["background", "foreground"])
def test_plain_double_click_carries_nothing_the_driver_would_refuse(driver, mode):
    backend, sent = driver()
    assert backend.click(x=5, y=5, click_count=2, **mode).ok
    assert sent == [("double_click", {"x": 5, "y": 5, **mode})]


@pytest.mark.parametrize("mode", [{}, {"delivery_mode": "foreground"}], ids=["background", "foreground"])
def test_folded_tools_do_the_same_input_under_the_old_result_name(driver, mode):
    backend, sent = driver(_FOLDED)
    window = {"kind": "window", "pid": 41, "window_id": 12}
    results = [backend.click(x=5, y=5, click_count=2, **mode), backend.key("ctrl+option+n", **mode), backend.move_cursor(4, 6)]
    assert all(r.ok for r in results) and [r.action for r in results] == ["double_click", "hotkey", "move_cursor"]
    assert sent == [("click", {"x": 5, "y": 5, "count": 2, **mode}),
                    ("press_key", {"key": "n", "modifiers": ["ctrl", "alt"], **mode}), ("hover", {"target": window, "x": 4, "y": 6})]
    sent.clear()  # what the old double click refused stays refused
    assert not backend.click(x=5, y=5, click_count=2, button="right").ok and sent == []


@pytest.mark.parametrize("path, straight", [
    ([[4, 6], [8, 9], [12, 12]], True), ([[4, 6], [7, 9], [12, 12]], True), ([[4, 6], [12, 12]], True),
    ([[4, 6], [8, 9], [12, 6]], False), ([[4, 6], [12, 12], [8, 9]], False), ([[4, 6], [8, 9], [4, 6]], False),
])
def test_a_held_path_is_one_drag_or_nothing_without_separate_press_and_release(driver, path, straight):
    backend, sent = driver(_FOLDED)
    result = backend.drag_path(path, lambda: None)
    assert result.ok is straight and result.action == "drag_path"
    assert sent == ([("drag", {"from_x": 4, "from_y": 6, "to_x": 12, "to_y": 12, "delivery_mode": "foreground"})] if straight else [])
    assert straight or result.code == "drag_path_unsupported"


_GESTURES = [({"button": "right"}, {"button": "right"}), ({"button": "middle"}, {"button": "middle"}),
             ({"modifiers": ["option"]}, {"modifier": ["alt"]})]


@pytest.mark.parametrize("asked, wire", _GESTURES)
@pytest.mark.parametrize("name, call", [
    ("double_click", lambda b, **kw: b.click(x=5, y=5, click_count=2, **kw)),
    ("drag", lambda b, **kw: b.drag(from_xy=(1, 2), to_xy=(3, 4), **kw)),
])
def test_another_gesture_is_sent_whole_or_refused_never_sent_as_a_plain_left_one(driver, name, call, asked, wire):
    plain = tuple(p for p in _PINNED[name] if p not in ("button", "modifier"))
    backend, sent = driver({**_PINNED, name: plain})
    assert not call(backend, **asked).ok and sent == []
    if name == "double_click":  # Windows lists `modifier` alone, for parity, and clicks without the held key
        backend, sent = driver({**_PINNED, name: (*plain, "modifier")})
        assert not call(backend, **asked).ok and sent == []
        assert call(backend).ok and sent == [(name, {"x": 5, "y": 5})]
    backend, sent = driver({**_PINNED, name: (*plain, "button", "modifier")})
    assert call(backend, **asked).ok
    assert [(n, {k: v for k, v in a.items() if k in ("button", "modifier")}) for n, a in sent] == [(name, wire)]


_CARD, _BIN = ("Card", (20, 40, 120, 40)), ("Bin", (360, 60, 180, 80))


def _window(*reads, scale=1, **over):
    """Each read of the window in turn, the last one repeating. ``frame`` is on the screen; ``screenshot_frame`` is in
    the pixels ``drag`` takes. A row may add driver fields (role, tree links); *over* is what is open over the window."""
    left, count = list(reads), iter(range(99))

    def read():
        n, rows = next(count), left.pop(0) if len(left) > 1 else left[0]
        return {"pid": 41, "window_id": 12, "screenshot_width": 760 * scale, "screenshot_height": 420 * scale, **over, "elements": [
            {"element_index": i, "role": "button", "label": label, "element_token": f"s{n}:{i}",
             "frame": {"x": x + 75, "y": y + 89, "w": w, "h": h},
             "screenshot_frame": {"x": x * scale, "y": y * scale, "w": w * scale, "h": h * scale}, **(more[0] if more else {})}
            for i, (label, (x, y, w, h), *more) in enumerate(rows)]}
    return read


def _in(parent, role):
    return {"role": role, "parent_index": parent, "depth": 1}


def _open(x, y):
    """A 160x80 popup of the app at a point of the window, in screen coordinates as the driver reports it."""
    return [{"window_id": 77, "bounds": {"x": x + 75, "y": y + 89, "width": 160, "height": 80}}]


_ROOT, _ON_CARD = {"depth": 0}, (70, 50, 20, 20)
_LINKED = [(*_CARD, _in(2, "list item")), (*_BIN, _in(2, "button")), ("page", (0, 0, 760, 420), {"role": "canvas", **_ROOT})]


@pytest.mark.parametrize("mode", [{}, {"delivery_mode": "foreground"}], ids=["background", "foreground"])
@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("rows", [
    [_CARD, _BIN, ("icon", _ON_CARD, {"role": "icon"}), ("panel", (0, 0, 760, 420))],
    [*_LINKED, ("Buy milk", _ON_CARD, _in(0, "label")), ("backdrop", (0, 0, 760, 420), _in(2, "panel"))],
], ids=["no tree links", "tree links"])
def test_element_drag_is_sent_as_centres_in_screenshot_pixels_even_beside_coordinates(driver, mode, scale, rows):
    # A row inside a panel, or holding its own icon or label, is not an overlap; nor is a menu open somewhere else.
    backend, sent = driver(read=_window(rows, scale=scale, popups=_open(200, 300)))
    backend.capture(mode="ax", pid=41, window_id=12)
    tool._dispatch(backend, "drag", {"from_element": 0, "to_element": 1, "from_coordinate": [1, 2], "to_coordinate": [3, 4], **mode})
    assert sent == [("drag", {"from_x": 80 * scale, "from_y": 60 * scale, "to_x": 450 * scale, "to_y": 100 * scale, **mode})]


@pytest.mark.parametrize("mode", [{}, {"delivery_mode": "foreground"}], ids=["background", "foreground"])
@pytest.mark.parametrize("reads, to", [
    (([_CARD, _BIN], [("Card", (20, 100, 120, 40)), _BIN]), 1),  # source moved after the capture
    (([_CARD, _BIN], [_CARD, ("Delete", _BIN[1])]), 1),  # target replaced in place
    (([_CARD, _BIN, ("Below", (20, 58, 250, 60))],), 1),  # middle also on a partly overlapping control
    (([("Card", (-90, 40, 120, 40)), _BIN],), 1),  # middle outside the window
    (([_CARD, _BIN],), 0),  # both ends are one point
], ids=["moved", "replaced", "overlapped", "outside", "same"])
def test_element_drag_sends_nothing_unless_both_points_are_certain(driver, mode, reads, to):
    backend, sent = driver(read=_window(*reads))
    backend.capture(mode="ax", pid=41, window_id=12)
    result = backend.drag(from_element=0, to_element=to, from_xy=(1, 2), to_xy=(3, 4), **mode)
    assert not result.ok and "No input was sent" in result.message and sent == []


@pytest.mark.parametrize("mode", [{}, {"delivery_mode": "foreground"}], ids=["background", "foreground"])
@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("rows, over", [
    ([_CARD, _BIN, ("Volume", _ON_CARD, {"role": "slider"})], {}),
    ([*_LINKED, ("Volume", _ON_CARD, _in(0, "slider"))], {}),
    ([*_LINKED, ("Clear", (400, 80, 100, 40), _in(1, "some new role"))], {}),
    ([*_LINKED, ("Saved", _ON_CARD, _in(2, "label"))], {}),  # not the card's own content: something drawn over it
    ([*_LINKED, ("Sheet", (0, 0, 760, 420), _in(2, "dialog"))], {}),
    ([_CARD, _BIN], {"popups": _open(400, 60)}),
    ([_CARD, _BIN], {"popups": _open(40, 40)}),
    ([_CARD, _BIN], {"dialogs": _open(400, 60)}),
    ([_CARD, _BIN], {"popups": [{"window_id": 77}]}),
    ([_CARD, _BIN], {"truncated": True}),
], ids=["nested", "nested linked", "unknown role in target", "overlay", "modal", "menu on target", "menu on source",
        "dialog", "menu somewhere unknown", "rows left out"])
def test_element_drag_never_presses_or_drops_on_another_control_or_an_open_menu(driver, mode, scale, rows, over):
    backend, sent = driver(read=_window(rows, scale=scale, **over))
    backend.capture(mode="ax", pid=41, window_id=12)
    result = backend.drag(from_element=0, to_element=1, **mode)
    assert (result.ok, result.code) == (False, "element_not_visible") and "No input was sent" in result.message and sent == []
