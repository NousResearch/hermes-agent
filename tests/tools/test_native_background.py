"""Actual profile policy plus semantic Safari actions; no live driver or user home."""
from types import SimpleNamespace

import pytest

from hermes_constants import get_hermes_home, set_hermes_home_override, reset_hermes_home_override
from tools.computer_use.backend import ActionResult
from tools.computer_use.cua_background import background_only, run_input
from tools.computer_use.cua_backend import CuaDriverBackend

pytestmark = pytest.mark.platforms("macos")


def test_real_config_policy_refuses_foreground_and_is_profile_scoped(tmp_path):
    (get_hermes_home() / "config.yaml").write_text("computer_use:\n  background_only: true\n")
    assert background_only()
    b = CuaDriverBackend()
    assert b.bring_to_front(pid=123, window_id=45).code == "background_only"
    assert b._action("click", {"delivery_mode": "foreground"}).code == "background_only"
    other = tmp_path / "secondary"; other.mkdir()
    token = set_hermes_home_override(other)
    try:
        assert not background_only()
    finally:
        reset_hermes_home_override(token)
    assert background_only()


def test_safari_address_input_uses_fresh_exact_tokens_and_confirm(monkeypatch):
    calls = []
    tokens = iter(["prepare:9", "first:10", "second:11"])
    def call_tool(name, args):
        return {"structuredContent": {"elements": [
            {"role": "AXTextField", "depth": 2, "element_token": next(tokens)},
            {"role": "AXTextField", "depth": 8, "element_token": "web:1"}]}}
    def action(name, args):
        calls.append((name, args))
        return ActionResult(ok=True, action=name)
    b = SimpleNamespace(_last_app="Safari", call_tool=call_tool, _action=action)
    target = {"pid": 12, "window_id": 34}
    from tools.computer_use import cua_background
    original = cua_background._address_field
    monkeypatch.setattr(cua_background, "_address_field",
                        lambda backend, pid, window_id, **kw: {**original(backend, pid, window_id), "_point": (45, 12)})
    run_input(b, "hotkey", {**target, "keys": ["cmd", "l"]})
    run_input(b, "type_text", {**target, "text": "https://example.com"})
    run_input(b, "press_key", {**target, "key": "return"})
    assert calls[0] == ("click", {**target, "x": 45, "y": 12, "delivery_mode": "background"})
    assert calls[1] == ("set_value", {**target, "element_token": "first:10", "value": "https://example.com"})
    assert calls[2] == ("click", {**target, "element_token": "second:11", "delivery_mode": "background", "action": "confirm"})
    assert b._background_address_target is None


def test_safari_ambiguous_field_refuses_without_typing_or_focus_fallback():
    b = SimpleNamespace(_last_app="Safari", _background_address_target=(12, 34),
                        call_tool=lambda *_: {"structuredContent": {"elements": []}},
                        _action=lambda *_: pytest.fail("must not dispatch uncertain input"))
    result = run_input(b, "type_text", {"pid": 12, "window_id": 34, "text": "secret"})
    assert result.code == "background_field_unavailable"


def test_finder_double_click_uses_verified_background_adapter():
    from bots.desktop.native_input import perform_input
    calls = []
    b = SimpleNamespace(_last_app="Finder",
                        click=lambda **kw: calls.append(("click", kw)) or ActionResult(ok=True, action="click"),
                        key=lambda key, **kw: calls.append((key, kw)) or ActionResult(ok=True, action="key"))
    perform_input(b, {"type": "click", "x": .5, "y": .5, "double": True}, (801, 601))
    assert calls == [("click", {"x": 400, "y": 300, "button": "left", "click_count": 2, "delivery_mode": "background", "bring_to_front": False})]


@pytest.mark.parametrize("amount", [0, 31, True, "3"])
def test_scroll_batch_is_bounded(amount):
    from bots.desktop.native_input import perform_input
    with pytest.raises(ValueError, match="Scroll amount"):
        perform_input(None, {"type": "scroll", "direction": "down", "amount": amount}, (800, 600))


def test_safari_implicit_capture_prefers_content_but_exact_target_is_honored(monkeypatch):
    from tools.computer_use import cua_background
    monkeypatch.setattr(cua_background, "background_only", lambda: True)
    windows = [{"window_id": 1, "title": ""}, {"window_id": 2, "title": "Test page"}]
    assert cua_background.capture_windows(windows, "Safari", False) == [windows[1]]
    assert cua_background.capture_windows(windows, "Safari", True) == windows
    assert cua_background.capture_windows(windows, "Finder", False) == windows


def test_preview_cannot_replace_tokens_between_address_read_and_write():
    import threading
    from tools.computer_use.cua_snapshot import snapshot_guard
    attempted, captured = threading.Event(), threading.Event()
    workers = []
    def preview():
        attempted.set()
        with snapshot_guard():
            captured.set()
    def read(*_):
        worker = threading.Thread(target=preview)
        workers.append(worker); worker.start()
        assert attempted.wait(1)
        return {"structuredContent": {"elements": [
            {"role": "AXTextField", "depth": 2, "element_token": "fresh:1"}]}}
    def action(*_):
        assert not captured.wait(.05), "preview must not invalidate the exact field token"
        return ActionResult(ok=True, action="set_value")
    b = SimpleNamespace(_last_app="Safari", _background_address_target=(12, 34),
                        call_tool=read, _action=action)
    try:
        assert run_input(b, "type_text", {"pid": 12, "window_id": 34, "text": "https://example.com"}).ok
        assert captured.wait(1)
    finally:
        for worker in workers:
            worker.join(2)
