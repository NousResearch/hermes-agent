"""Main desktop input remains opt-in, profile-scoped and fenced by screen ownership."""
from types import SimpleNamespace

import pytest

from hermes_constants import get_hermes_home, set_hermes_home_override, reset_hermes_home_override
from bots.desktop import lease, native, native_desktop, native_preview, placement
from tools.computer_use.backend import ActionResult, CaptureResult

pytestmark = pytest.mark.platforms("macos")


@pytest.fixture
def desktop(monkeypatch, tmp_path):
    from tools.computer_use import cua_backend_driver
    (get_hermes_home() / "config.yaml").write_text('bot_desktop:\n  native_macos: true\n  native_mode: desktop\ncomputer_use:\n  background_only: false\n')
    monkeypatch.setattr(placement, "_terminal_backend", lambda: "local")
    monkeypatch.setattr(native, "_owner_path", lambda: tmp_path / "owner")
    monkeypatch.setattr(cua_backend_driver, "cua_driver_binary_available", lambda: True)
    monkeypatch.setattr(native_preview, "display_image", lambda *a: (None, {"data_url": "fixture"}))
    monkeypatch.setattr(native_desktop, "_real_pointer", lambda: None)  # never post real events in tests
    native.start()
    yield
    native.stop()


class Backend:
    def __init__(self):
        self.size = (1600, 1000)
        self._desktop_capture = self.size
        self._last_app = "screen"
        self._session = SimpleNamespace(supports_input_property=lambda *a: True)
        self.calls = []
        self.on_capture = lambda: None

    def capture(self, **kwargs):
        self.on_capture()
        return CaptureResult(mode="vision", png_b64="fixture", width=self.size[0], height=self.size[1])

    def _action(self, name, args):
        self.calls.append((name, args))
        return ActionResult(ok=True, action=name)


def viewer():
    v = native.NativeViewer("test-viewer")
    v.backend = Backend()
    return v


def test_desktop_ignores_stale_window_and_fences_input(desktop, monkeypatch):
    monkeypatch.setattr(native, "target", lambda: {"pid": -1, "window_id": 999})
    v = viewer()
    f = v.frame()
    assert f["target"] == native_desktop.TARGET and f["windows"] == []
    click = {"type": "click", "x": .5, "y": .5, "frame_id": f["frame_id"]}
    with pytest.raises(ValueError, match="Take over"):
        v.dispatch(click)
    lease.acquire("test-viewer")
    with pytest.raises(ValueError, match="Stale"):
        v.dispatch(click)
    click["frame_id"] = v.frame()["frame_id"]
    v.dispatch(click)
    assert v.backend.calls == [("click", {"x": 800, "y": 500, "button": "left", "count": 1, "target": native_desktop.TARGET})]
    with pytest.raises(ValueError, match="Stale"):
        v.dispatch(click)


def test_geometry_and_takeover_changes_prevent_input(desktop):
    v = viewer();lease.acquire("test-viewer")
    f = v.frame();v.backend.size = (800, 600)
    with pytest.raises(ValueError, match="geometry"):
        v.dispatch({"type": "text", "text": "must not type", "frame_id": f["frame_id"]})
    f = v.frame();v.backend.on_capture = lambda: lease.release("test-viewer")
    with pytest.raises(ValueError, match="Control changed"):
        v.dispatch({"type": "key", "key": "return", "frame_id": f["frame_id"]})
    assert v.backend.calls == []


def test_model_dispatch_consumes_capture_and_retains_approval_boundary(desktop):
    from tools.computer_use.tool import _dispatch, handle_computer_use
    b = Backend()
    result = _dispatch(b, "double_click", {"coordinate": [300, 250]})
    assert '"ok": true' in result and b._desktop_capture is None
    assert b.calls == [("click", {"x": 300, "y": 250, "button": "left", "count": 2, "target": native_desktop.TARGET})]
    lease.acquire("human")
    assert "human_has_control" in handle_computer_use({"action": "capture", "app": "screen"})


def test_desktop_opt_in_is_profile_scoped_and_background_policy_still_blocks(desktop, tmp_path):
    b = Backend()
    assert native.desktop_mode()
    other = tmp_path / "secondary";other.mkdir()
    token = set_hermes_home_override(other)
    try:
        assert not native.desktop_mode()
        with pytest.raises(ValueError, match="requires"):
            native_desktop.send_input(b, {"type": "key", "key": "cmd+l"}, b.size)
    finally:
        reset_hermes_home_override(token)
    path = get_hermes_home() / "config.yaml"
    path.write_text(path.read_text().replace('background_only: false', 'background_only: true'))
    with pytest.raises(ValueError, match="requires"):
        native_desktop.send_input(b, {"type": "text", "text": "blocked"}, b.size)
    assert b.calls == []


def test_unknown_delivery_is_not_replayed_and_screen_change_discards_frame(desktop):
    v = viewer();lease.acquire("test-viewer");f = v.frame()
    def uncertain(name, args):
        v.backend.calls.append(name)
        return ActionResult(ok=False, action=name, message="Outcome unknown")
    v.backend._action = uncertain
    command = {"type": "key", "key": "cmd+l", "frame_id": f["frame_id"]}
    with pytest.raises(RuntimeError, match="unknown"):
        v.dispatch(command)
    with pytest.raises(ValueError, match="Stale"):
        v.dispatch(command)
    assert v.backend.calls == ["press_key"]
    v.backend.on_capture = lambda: lease.acquire("other-viewer")
    assert v.frame()["type"] == "paused"


def test_pointer_position_is_normalized_or_none():
    from bots.desktop.native_desktop import pointer_position
    pos = pointer_position()
    assert pos is None or (set(pos) == {"x", "y"} and all(0 <= pos[k] <= 1 for k in pos))


def test_desktop_frame_carries_the_mac_pointer(desktop, monkeypatch):
    from bots.desktop import native_desktop
    monkeypatch.setattr(native_desktop, "pointer_position", lambda: {"x": 0.25, "y": 0.75})
    v = viewer()
    lease.acquire("test-viewer")
    f = v.frame()
    assert f["type"] == "frame" and f["cursor"] == {"x": 0.25, "y": 0.75}


class FakeHid:
    def __init__(self):
        self.calls = []

    def move(self, x, y):
        self.calls.append(("move", x, y))

    def click(self, x, y, button, count):
        self.calls.append(("click", x, y, button, count))

    def scroll(self, direction, amount):
        self.calls.append(("scroll", direction, amount))


def test_viewer_input_uses_the_real_pointer_over_any_window(desktop, monkeypatch):
    hid = FakeHid()
    monkeypatch.setattr(native_desktop, "_real_pointer", lambda: hid)
    sent = []
    monkeypatch.setattr(native_desktop, "send_input", lambda *a: sent.append(a))
    v = viewer()
    v.dispatch({"type": "frame", "hover": {"x": .5, "y": .5}})
    assert hid.calls == []                                   # no control yet: the pointer never moves
    lease.acquire("test-viewer")
    f = v.dispatch({"type": "frame", "hover": {"x": .25, "y": .75}})
    assert hid.calls == [("move", .25, .75)]
    f = v.dispatch({"type": "click", "x": .4, "y": .6, "double": True, "frame_id": f["frame_id"]})
    v.dispatch({"type": "scroll", "direction": "down", "amount": 3, "x": .4, "y": .6, "frame_id": f["frame_id"]})
    assert hid.calls[1:] == [("click", .4, .6, "left", 2), ("move", .4, .6), ("scroll", "down", 3)]
    assert sent == []                                        # synthetic per-app delivery was not used
    v.dispatch({"type": "frame", "hover": {"x": 2, "y": .5}})
    assert len(hid.calls) == 4                               # out-of-range hover is ignored
