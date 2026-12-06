"""Native window screen contracts: ownership, leases, stale targets and Retina input."""
import os

import pytest

from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from bots.desktop import lease, native, placement, native_preview
from bots.desktop.native_input import native_point
from tools.computer_use.backend import ActionResult, CaptureResult, UIElement

pytestmark = pytest.mark.platforms("macos")


@pytest.fixture
def screen(monkeypatch, tmp_path):
    from hermes_cli import config
    from tools.computer_use import cua_backend_driver
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"bot_desktop": {"native_macos": True}})
    monkeypatch.setattr(placement, "_terminal_backend", lambda: "local")
    monkeypatch.setattr(native, "_owner_path", lambda: tmp_path / "owner.json")
    monkeypatch.setattr(cua_backend_driver, "cua_driver_binary_available", lambda: True)
    monkeypatch.setattr(native_preview, "capture_preview", lambda b, selected: b.capture())
    monkeypatch.setattr(native_preview, "display_image", lambda cap, previous, identity: (None, {"data_url": "fixture"}))
    native.start()
    yield
    native.stop()


class Backend:
    def __init__(self):
        self.windows = [{"pid": os.getpid(), "window_id": 42, "app_name": "Finder", "title": "Fixture"}]
        self.calls = []
        self.on_capture = lambda: None

    def list_windows(self):
        return self.windows

    def capture(self, **kwargs):
        self.on_capture()
        return CaptureResult(mode="som", width=1840, height=928, png_b64="fixture",
                             elements=[UIElement(0, "AXWindow", bounds=(267, 89, 920, 464))])

    def click(self, **kwargs):
        self.calls.append(kwargs)
        return ActionResult(ok=True, action="click")


def viewer():
    v = native.NativeViewer("viewer-a")
    v.backend = Backend()
    return v


def test_screen_ownership_is_exclusive_and_released(screen, tmp_path):
    first = get_hermes_home()
    other = tmp_path / "other"; other.mkdir()
    token = set_hermes_home_override(other)
    try:
        with pytest.raises(RuntimeError, match="Another profile"):
            native.start()
        assert not native.running()
    finally:
        reset_hermes_home_override(token)
    assert native.running()
    native.stop()
    token = set_hermes_home_override(other)
    try:
        native.start()
        assert native.running()
        native.stop()
    finally:
        reset_hermes_home_override(token)
    assert get_hermes_home() == first


def test_viewer_requires_lease_and_fresh_frame_and_maps_retina(screen):
    v = viewer()
    frame = v.dispatch({"type": "frame"})
    click = {"type": "click", "x": 0.5, "y": 0.5, "frame_id": frame["frame_id"]}
    with pytest.raises(ValueError, match="Take over"):
        v.dispatch(click)
    lease.acquire("viewer-a")
    with pytest.raises(ValueError, match="Stale"):
        v.dispatch(click)
    click["frame_id"] = v.frame()["frame_id"]
    v.dispatch(click)
    assert v.backend.calls == [{"x": 920, "y": 464, "button": "left", "click_count": 1, "delivery_mode": "background", "bring_to_front": False}]
    with pytest.raises(ValueError, match="Stale"):
        v.dispatch(click)
    lease.release("viewer-a")


def test_takeover_during_capture_discards_frame_and_foreign_viewer_cannot_watch(screen):
    v = viewer()
    v.backend.on_capture = lambda: lease.acquire("viewer-b")
    assert v.frame()["type"] == "paused"
    assert not v.frame_id
    assert v.frame()["type"] == "paused"
    assert not v.backend.calls


def test_closed_window_and_recycled_pid_do_not_fall_back(screen):
    v = viewer()
    v.frame()
    v.backend.windows = [{"pid": os.getpid(), "window_id": 43, "app_name": "Finder"}]
    v._window_cache_at = 0
    assert v.frame()["type"] == "empty"
    assert not v.frame_id
    selected = native.target()
    selected["created"] = 0
    v.backend.windows[0]["window_id"] = 42
    with pytest.raises(ValueError, match="relaunched"):
        v._validate_target(selected, v.backend.windows)


def test_app_selection_is_validated_by_backend_not_client(screen):
    v = viewer()
    lease.acquire("viewer-a")
    v.backend.windows.append({"pid": os.getpid(), "window_id": 99, "app_name": "Other app"})
    with pytest.raises(ValueError, match="unavailable or not enabled"):
        v.dispatch({"type": "select", "pid": os.getpid(), "window_id": 99})


def test_native_does_not_escape_ssh_placement(screen, monkeypatch):
    monkeypatch.setattr(placement, "_terminal_backend", lambda: "ssh")
    assert not native.enabled()
    assert not native.running()


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), True, "0.5"])
def test_pointer_rejects_outside_or_non_numeric_coordinates(value):
    with pytest.raises(ValueError):
        native_point({"x": value, "y": 0.5}, (1456, 734))


def test_double_click_uses_fresh_accessibility_element(screen):
    v = viewer()
    original = v.backend.capture
    def capture(**kwargs):
        cap = original(**kwargs)
        cap.elements.append(UIElement(7, "AXImage", label="Folder", bounds=(650, 280, 150, 100)))
        return cap
    v.backend.capture = capture
    lease.acquire("viewer-a")
    frame = v.frame()
    v.dispatch({"type": "click", "x": .5, "y": .5, "double": True, "frame_id": frame["frame_id"]})
    assert v.backend.calls == [{"element": 7, "button": "left", "click_count": 2,
                               "delivery_mode": "background", "bring_to_front": False}]


def test_scroll_carries_pointer_to_bind_exact_window():
    from types import SimpleNamespace
    from bots.desktop.native_input import perform_input
    calls = []
    perform_input(SimpleNamespace(scroll=lambda **kwargs: calls.append(kwargs)),
                  {"type": "scroll", "direction": "down"}, (1456, 768))
    assert calls == [{"direction": "down", "amount": 3, "x": 728, "y": 384,
                      "delivery_mode": "background", "bring_to_front": False}]


def test_opened_file_app_is_profile_scoped_and_removed_on_stop(screen, tmp_path):
    window = {"pid": os.getpid(), "window_id": 70, "app_name": "Document Editor"}
    assert "document editor" not in native.allowed_apps()
    native.record_file_target(window)
    assert "document editor" in native.allowed_apps() and native.target()["window_id"] == 70
    other = tmp_path / "other-profile"; other.mkdir()
    token = set_hermes_home_override(other)
    try:
        assert "document editor" not in native.allowed_apps()
    finally:
        reset_hermes_home_override(token)
    native.stop()
    assert "document editor" not in native.allowed_apps()
