"""run_steps batches only existing input actions and keeps every single-action protection per step."""
import json
import threading

import pytest

from bots.desktop import lease
from tests.computer_use_fakes import NoopBackend, noop_stub
from tools import context
from tools.computer_use import tool
from tools.computer_use.backend import CaptureResult, UIElement
from tools.computer_use.notebook import Notebook
from tools.computer_use_tool import registry


@pytest.mark.parametrize("after", [False, True])
def test_trailing_wait_preserves_capture_after(monkeypatch, after):
    monkeypatch.setattr(tool, "_capture_after_mode", lambda: "ax")
    backend = NoopBackend()
    backend._last_target = {"pid": 41, "window_id": 12}
    args = {"steps": [{"action": "click", "coordinate": [5, 5]}, {"action": "wait", "seconds": 0}],
            "capture_after": after}
    out = json.loads(tool._dispatch(backend, "run_steps", args))
    assert out["completed"] == 2 and out["last_step"] == "wait"
    assert [name for name, _ in backend.calls] == (["click", "capture"] if after else ["click"])
    if after:
        assert out["mode"] == "ax" and backend.calls[-1][1]["window_id"] == 12


def test_stopped_step_retains_partial_delivery_counts():
    counts = {"delivered_chars": 3, "requested_chars": 5}
    result = {"ok": False, "action": "type_text", "code": "type_text_incomplete", "meta": counts}
    assert tool._step_receipt(result)["meta"] == counts
    assert "meta" not in tool._step_receipt({"ok": True, "action": "type_text", "meta": counts})


def test_batch_refuses_per_step_targeting_delivery_and_blocked_input():
    refused = {
        "foreground step": [{"action": "type", "text": "x", "delivery_mode": "foreground"}],
        "other-app step": [{"action": "click", "element": 1, "app": "Terminal"}],
        "native driver shape": [{"tool": "type_text", "args": {"text": "x"}}],
        "non-input action": [{"action": "focus_app", "app": "Terminal"}],
        "unhashable action": [{"action": ["click"]}, {"action": {"a": 1}}],
        "blocked combo later": [{"action": "type", "text": "ok"}, {"action": "key", "keys": "ctrl+alt+delete"}],
        "blocked text": [{"action": "type", "text": "rm -rf /"}],
        "short coordinate": [{"action": "click", "coordinate": [1]}],
        "bad scroll amount": [{"action": "scroll", "direction": "down", "amount": "lots"}],
        "null text": [{"action": "type", "text": None}],
        "list keys": [{"action": "key", "keys": ["ctrl", "s"]}],
        "modifier only": [{"action": "type", "text": "first"}, {"action": "key", "keys": "ctrl"}],
        "negative index": [{"action": "click", "element": -1}],
        "missing keys": [{"action": "key"}],
        "missing click target later": [{"action": "type", "text": "ok"}, {"action": "click"}],
        "missing control": [{"action": "set_value", "value": "x"}],
    }
    for name, steps in refused.items():
        assert tool._reject_unsafe("run_steps", {"action": "run_steps", "steps": steps}) is not None, name
    assert tool._reject_unsafe("run_steps", {"action": "run_steps", "steps": [
        {"action": "type", "text": "hi"}, {"action": "key", "keys": "return"},
        {"action": "scroll", "direction": "down", "coordinate": [None, 100]}]}) is None


class _Recorder:
    """Backend that records the inputs it was sent and answers with real ActionResults."""

    def __init__(self, effect=None):
        self.sent, self.effect = [], effect

    def type_text(self, text, **_):
        self.sent.append(("type", text))
        return tool.ActionResult(ok=True, action="type_text", effect=self.effect)

    def click(self, **kw):
        self.sent.append(("click", kw.get("element")))
        return tool.ActionResult(ok=True, action="click")


_BATCH = {"action": "run_steps", "steps": [{"action": "type", "text": "a"}, {"action": "click", "element": 3}]}


@pytest.mark.parametrize("stop", ["before", "after_type", "abandoned"])
def test_interrupt_stops_only_the_current_batch(monkeypatch, stop):
    abandoned = threading.Event()
    session = "interrupt-batch"
    batch = {"action": "run_steps", "steps": [{"action": "type", "text": "a"},
                                             {"action": "click", "coordinate": [5, 5]}]}

    class Recorder(NoopBackend):
        _last_target = None
        notebook = Notebook()

        def _clear_active_target(self):
            self._last_target = None
            self.notebook.invalidate()

        def capture(self, **kwargs):
            self._last_target = {"pid": 41, "window_id": 12}
            return CaptureResult("ax", 100, 100, elements=[UIElement(1, "button", "Ready")])

    def finish_type(_):
        if stop != "fresh":
            context.set_interrupt(True)
            if stop == "abandoned":
                abandoned.set()
                context.set_interrupt(False)
        return tool.ActionResult(ok=True, action="type_text")

    def dispatch(args):
        raw = registry.dispatch("computer_use", args, session_id=session)
        assert isinstance(raw, str)
        return json.loads(raw)

    backend = Recorder()
    monkeypatch.setattr(Recorder, "type_text", noop_stub("type", "text", result=finish_type))
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(tool, "_new_backend", lambda mode: backend)
    monkeypatch.setattr(tool, "_approval_callback", lambda *args, **kwargs: "once")
    try:
        assert "error" not in dispatch({"action": "capture", "mode": "ax"})
        with context.bound_call_abandoned(abandoned):
            if stop == "before":
                context.set_interrupt(True)
            out = dispatch(batch)
            assert context.is_interrupted() == (stop != "abandoned")
        sent = [name for name, _ in backend.calls if name in {"type", "click"}]
        assert sent == ([] if stop == "before" else ["type"])
        assert not out["ok"] and "interrupt" in out["error"].lower()
        assert "do not replay" in out["error"].lower()
        assert (out["completed"], out["failed_step"]) == (len(sent), len(sent) + 1)

        context.set_interrupt(False)
        stop = "fresh"
        backend.calls.clear()
        assert "error" not in dispatch({"action": "capture", "mode": "ax"})
        assert dispatch(batch)["completed"] == 2
        assert [name for name, _ in backend.calls if name in {"type", "click"}] == ["type", "click"]
    finally:
        context.set_interrupt(False)
        tool.release_computer_use_session(session)


def test_takeover_or_suspected_noop_after_step_one_sends_no_later_input(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    backend, admitted = _Recorder(), lease.assert_agent_may_act()

    def fence():  # the handler's real lease fence; the human takes over right after step 1 lands
        if backend.sent:
            lease.acquire("viewer-1")
        if lease.get().epoch != admitted.epoch:
            raise lease.HumanHasControl("taken over")

    with pytest.raises(lease.HumanHasControl):
        tool._dispatch(backend, "run_steps", _BATCH, fence=fence)
    assert backend.sent == [("type", "a")]

    noop = _Recorder(effect="suspected_noop")
    out = json.loads(tool._dispatch(noop, "run_steps", _BATCH))
    assert noop.sent == [("type", "a")] and (out["completed"], out["failed_step"]) == (0, 1)
