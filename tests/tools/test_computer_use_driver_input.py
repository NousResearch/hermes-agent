"""Input reaches the driver as the gesture that was asked for, in the words its own strict schema accepts, or not at all."""
import pytest

from tools.computer_use.cua_backend import CuaDriverBackend

_POINTER = ("pid", "window_id", "x", "y", "element_token", "session", "delivery_mode")
_PINNED = {  # cua-driver 0.82.1
    "click": (*_POINTER, "button", "modifier"),
    "hotkey": ("pid", "window_id", "keys", "session", "delivery_mode"),
    "press_key": ("pid", "window_id", "key", "session", "delivery_mode"),
}


@pytest.fixture
def driver(monkeypatch):
    """A backend on a strict driver: an argument outside *schemas* fails the action, as the real one does."""
    def build(schemas=_PINNED, read=None):
        backend, sent = CuaDriverBackend(), []
        backend._set_active_target({"pid": 41, "window_id": 12})
        backend._session._tool_schemas = {name: {"properties": dict.fromkeys(props)} for name, props in schemas.items()}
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
