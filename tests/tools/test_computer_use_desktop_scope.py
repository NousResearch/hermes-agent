"""#135835: window-less pointer input, and scrolls that land on the window instead of the shell.

Shell surfaces (GNOME desktop icons, dock, top bar; macOS menu bar extras) are not windows, so
after a full-screen capture there is no sticky target and every coordinate click used to be
refused. Drivers whose live schema accepts ``scope`` take a screen-absolute ``scope: "desktop"``
form instead. Separately, ``scroll`` dropped x/y unless ``input.scroll.coordinates`` was
advertised, which no shipped driver does on Linux or macOS although their schemas accept x/y,
and models usually scroll with no point at all: the wheel then lands under the REAL pointer,
which on GNOME is often the shell and switches workspaces.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest


@pytest.fixture(autouse=True)
def _reset_computer_use_state():
    from tests.computer_use_fakes import reset_backend

    reset_backend()
    yield
    reset_backend()


class _FakeSession:
    def __init__(self, input_properties: Optional[dict[str, set[str]]] = None) -> None:
        self.input_properties = input_properties or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call_tool(self, name: str, args: dict[str, Any], timeout: float = 30.0):
        self.calls.append((name, dict(args)))
        return {"isError": False, "data": {}, "structuredContent": {"effect": "confirmed"}}

    def supports_capability(self, capability: str, tool: Optional[str] = None) -> bool:
        return False

    def supports_input_property(self, tool: str, prop: str) -> bool:
        return prop in self.input_properties.get(tool, set())

    def _has_tool(self, name: str) -> bool:
        return name in self.input_properties or name == "bring_to_front"


MODERN = {"click": {"pid", "window_id", "x", "y", "scope", "count", "button", "element_token"},
          "scroll": {"pid", "window_id", "x", "y", "scope", "direction", "amount"}}
LEGACY = {"click": {"pid", "window_id", "x", "y", "button"}, "scroll": {"pid", "window_id", "direction", "amount"}}


def _backend(props, *, target: bool):
    from tools.computer_use.cua_backend import CuaDriverBackend

    backend = CuaDriverBackend.__new__(CuaDriverBackend)
    backend._session = _FakeSession(props)
    backend._session_id = "hermes-session"
    backend._clear_active_target()
    if target:
        backend._active_pid, backend._active_window_id = 42, 7
    return backend


def _sent(backend, tool: str) -> dict[str, Any]:
    calls = [args for name, args in backend._session.calls if name == tool]
    assert calls, f"no {tool} call reached the driver: {backend._session.calls}"
    return calls[-1]


# --- window-less clicks -------------------------------------------------------------------------


def test_untargeted_click_goes_screen_absolute_when_the_schema_accepts_scope():
    b = _backend(MODERN, target=False)
    result = b.click(x=1388, y=665)
    assert result.ok, result
    sent = _sent(b, "click")
    assert sent["scope"] == "desktop" and (sent["x"], sent["y"]) == (1388, 665)
    assert "pid" not in sent and "window_id" not in sent


def test_untargeted_double_click_keeps_its_count():
    b = _backend(MODERN, target=False)
    assert b.click(x=10, y=20, click_count=2).ok
    assert _sent(b, "click")["count"] == 2


def test_modifiers_are_refused_on_the_desktop_route():
    b = _backend(MODERN, target=False)
    result = b.click(x=10, y=20, modifiers=["ctrl"])
    assert not result.ok and "desktop" in result.message.lower()
    assert not b._session.calls


def test_older_drivers_keep_the_original_refusal():
    b = _backend(LEGACY, target=False)
    result = b.click(x=10, y=20)
    assert not result.ok and "capture" in result.message.lower()
    assert not [c for c in b._session.calls if c[0] == "click"]


def test_a_targeted_click_never_switches_to_desktop_scope():
    b = _backend(MODERN, target=True)
    assert b.click(x=10, y=20).ok
    sent = _sent(b, "click")
    assert "scope" not in sent and sent["pid"] == 42


# --- scroll aiming ------------------------------------------------------------------------------


def test_scroll_sends_the_point_when_only_the_schema_accepts_it():
    b = _backend(MODERN, target=True)
    assert b.scroll(direction="down", x=300, y=200).ok
    sent = _sent(b, "scroll")
    assert (sent["x"], sent["y"]) == (300, 200)


def test_an_unaimed_scroll_aims_at_the_centre_of_the_captured_window():
    b = _backend(MODERN, target=True)
    b._last_window_dims = (1018, 757)
    assert b.scroll(direction="down").ok
    sent = _sent(b, "scroll")
    assert (sent["x"], sent["y"]) == (509, 378)


def test_an_unaimed_scroll_without_a_capture_stays_unaimed():
    b = _backend(MODERN, target=True)
    assert b.scroll(direction="down").ok
    assert "x" not in _sent(b, "scroll")


def test_legacy_scroll_schemas_still_never_see_coordinates():
    b = _backend(LEGACY, target=True)
    b._last_window_dims = (800, 600)
    assert b.scroll(direction="down", x=5, y=5).ok
    sent = _sent(b, "scroll")
    assert "x" not in sent and "y" not in sent


def test_clearing_the_target_forgets_the_window_size():
    b = _backend(MODERN, target=True)
    b._last_window_dims = (800, 600)
    b._clear_active_target()
    assert b._last_window_dims is None
