"""Input actions must not silently deliver to a different app than requested.

Live QA (Aug 2026, KDE desktop): with kcalc as the sticky target,
``type(text="777", app="kate")`` reported ok:true and typed 777 into
KCALC — app= was silently dropped on every input action. The guard
refuses provable mismatches with a one-call fix instruction. Also covers
the unknown-action suggestion hint (model emitted "hotkey" for "key").

Regression for #162012: ``pid`` / ``window_id`` on an input action were
dropped the same way, so ids naming a window that was never captured still
delivered to the captured one.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.computer_use_fakes import NoopBackend, reset_backend
from tools.computer_use import tool
from tools.computer_use.tool import (
    _INPUT_ACTIONS,
    _dispatch,
    _input_target_mismatch,
)

def _backend(last_app):
    return SimpleNamespace(_last_app=last_app)

# ── mismatch predicate ──────────────────────────────────────────────────

def test_clear_mismatch_returns_current_app():
    assert _input_target_mismatch(_backend("kcalc"), "kate") == "kcalc"

def test_same_app_no_mismatch():
    assert _input_target_mismatch(_backend("kate"), "kate") is None

def test_substring_variants_no_mismatch():
    # list_windows names are localized/variant; never refuse fuzzy matches.
    assert _input_target_mismatch(_backend("Google-chrome"), "chrome") is None
    assert _input_target_mismatch(_backend("chrome"), "Google-chrome") is None

def test_unknown_current_target_fails_open():
    assert _input_target_mismatch(_backend(None), "kate") is None
    assert _input_target_mismatch(_backend(""), "kate") is None

# ── dispatch guard ──────────────────────────────────────────────────────

def _dispatch_result(backend, action, args):
    return json.loads(_dispatch(backend, action, args))

def test_type_with_mismatched_app_refused():
    backend = _backend("kcalc")
    out = _dispatch_result(backend, "type", {"text": "777", "app": "kate"})
    assert out["ok"] is False
    assert out["code"] == "input_target_mismatch"
    assert "kcalc" in out["error"] and "kate" in out["error"]
    assert "capture(app='kate')" in out["error"]

def test_click_with_mismatched_app_refused():
    out = _dispatch_result(_backend("kcalc"), "click", {"element": 3, "app": "kate"})
    assert out["code"] == "input_target_mismatch"

def _fake_action_result(action="type_text"):
    from tools.computer_use.backend import ActionResult

    return ActionResult(ok=True, action=action, message="done")

def test_type_with_matching_app_reaches_backend():
    backend = _backend("kate")
    calls = {}

    def _type_text(text, **kw):
        calls["text"] = text
        return _fake_action_result()

    backend.type_text = _type_text
    out = _dispatch_result(backend, "type", {"text": "hi", "app": "kate"})
    assert calls["text"] == "hi"
    assert out.get("ok") is True

def test_type_without_app_unchanged():
    """Legacy flows that never pass app= keep working (fail open)."""
    backend = _backend("kcalc")
    backend.type_text = lambda text, **kw: _fake_action_result()
    out = _dispatch_result(backend, "type", {"text": "9"})
    assert out.get("ok") is True

# ── pid / window_id guard ───────────────────────────────────────────────

def _recording_backend(pid=100, window_id=1):
    backend = NoopBackend()
    backend._last_target = {"pid": pid, "window_id": window_id}
    return backend

@pytest.mark.parametrize("action", sorted(_INPUT_ACTIONS))
def test_every_input_action_refuses_another_window_before_delivery(action):
    backend = _recording_backend()
    out = _dispatch_result(backend, action, {"pid": 100, "window_id": 2})
    assert out["ok"] is False
    assert out["action"] == action
    assert out["code"] == "input_target_mismatch"
    assert "window_id=2" in out["error"] and "window_id=1" in out["error"]
    assert backend.calls == []

def test_another_pid_alone_is_refused_before_delivery():
    backend = _recording_backend()
    out = _dispatch_result(backend, "type", {"text": "hi", "pid": 200})
    assert out["code"] == "input_target_mismatch"
    assert "pid=200" in out["error"] and "pid=100" in out["error"]
    assert backend.calls == []

def test_another_pid_is_refused_when_the_window_cannot_settle_it():
    """The sticky target has no window id to compare, so the pid is the only evidence."""
    backend = _recording_backend(window_id=None)
    out = _dispatch_result(backend, "type", {"text": "hi", "pid": 200, "window_id": 2})
    assert out["code"] == "input_target_mismatch"
    assert backend.calls == []

def test_full_mismatch_names_the_capture_call_that_fixes_it():
    out = _dispatch_result(_recording_backend(), "key", {"keys": "return", "pid": 200, "window_id": 2})
    assert out["code"] == "input_target_mismatch"
    assert "capture(pid=200, window_id=2)" in out["error"]

@pytest.mark.parametrize("ids", [
    {},                                 # legacy flows never pass ids
    {"pid": 100, "window_id": 1},       # the captured window itself
    {"pid": "100", "window_id": "1"},   # same ids as numeric strings
    {"window_id": 1},
    {"pid": 200, "window_id": 1},       # the window id settles it: a pid from another listing may differ
    {"pid": 0, "window_id": 0},         # providers zero-fill optional integers
    {"pid": None, "window_id": None},
])
def test_ids_that_do_not_name_another_window_reach_the_backend(ids):
    backend = _recording_backend()
    out = _dispatch_result(backend, "type", {"text": "hi", **ids})
    assert out["ok"] is True
    assert [(name, call["text"]) for name, call in backend.calls] == [("type", "hi")]

def test_numeric_string_naming_another_window_is_refused():
    backend = _recording_backend()
    out = _dispatch_result(backend, "click", {"element": 3, "pid": "100", "window_id": "2"})
    assert out["code"] == "input_target_mismatch"
    assert backend.calls == []

def test_tool_handler_refuses_another_window_before_delivery(grant_computer_use_approvals, monkeypatch):
    backend = _recording_backend()
    reset_backend()
    monkeypatch.setattr(tool, "_new_backend", lambda mode: backend)
    try:
        out = json.loads(tool.handle_computer_use({"action": "type", "text": "hi", "pid": 200, "window_id": 2}))
    finally:
        reset_backend()
    assert out["code"] == "input_target_mismatch"
    assert backend.calls == []

def test_ids_without_a_known_target_are_left_to_the_backend():
    """Nothing to compare against: the guard proves no mismatch, and the backend decides (cua refuses below)."""
    backend = NoopBackend()
    out = _dispatch_result(backend, "type", {"text": "hi", "pid": 200, "window_id": 2})
    assert out["ok"] is True
    assert [name for name, _ in backend.calls] == ["type"]

# The same contract through the real cua backend; only the driver session is stubbed.

_WINDOWS = [
    {"app_name": "Notes", "pid": 100, "window_id": 1, "is_on_screen": True, "title": "A", "z_index": 1},
    {"app_name": "Mail", "pid": 200, "window_id": 2, "is_on_screen": True, "title": "B", "z_index": 0},
]

def _cua_backend():
    from tools.computer_use.cua_backend import CuaDriverBackend

    backend = CuaDriverBackend()
    backend._session = MagicMock()
    backend._session.call_tool.return_value = {
        "data": "", "images": [], "structuredContent": {"windows": _WINDOWS}, "isError": False}
    return backend

def _driver_calls(backend, tool):
    return [call.args[1] for call in backend._session.call_tool.call_args_list if call.args[0] == tool]

def test_cua_input_naming_an_uncaptured_window_sends_nothing_to_the_driver():
    backend = _cua_backend()
    backend.capture(mode="ax", pid=100, window_id=1)

    out = _dispatch_result(backend, "type", {"text": "for B", "pid": 200, "window_id": 2})

    assert out["code"] == "input_target_mismatch"
    assert _driver_calls(backend, "type_text") == []

def test_cua_input_follows_the_window_once_it_is_captured():
    backend = _cua_backend()
    backend.capture(mode="ax", pid=100, window_id=1)
    backend.capture(mode="ax", pid=200, window_id=2)

    out = _dispatch_result(backend, "type", {"text": "for B", "pid": 200, "window_id": 2})

    assert out["ok"] is True
    (sent,) = _driver_calls(backend, "type_text")
    assert (sent["pid"], sent["window_id"], sent["text"]) == (200, 2, "for B")

def test_cua_ids_before_any_capture_send_nothing_to_the_driver():
    backend = _cua_backend()

    out = _dispatch_result(backend, "type", {"text": "for B", "pid": 200, "window_id": 2})

    assert out["ok"] is False
    assert _driver_calls(backend, "type_text") == []

# ── unknown-action suggestions ──────────────────────────────────────────
