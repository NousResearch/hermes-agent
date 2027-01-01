"""run_steps batches only existing input actions and keeps every single-action protection per step."""
import json

import pytest

from bots.desktop import lease
from tools.computer_use import tool


@pytest.mark.parametrize("after", [False, True])
def test_trailing_wait_preserves_capture_after(monkeypatch, after):
    from tests.computer_use_fakes import NoopBackend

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


@pytest.mark.parametrize("status", [{}, {"verified": True}, {"effect": "confirmed"}])
def test_partial_typing_stops_before_the_next_click(monkeypatch, status):
    backend = _Recorder()
    counts = {"delivered_chars": 7, "requested_chars": 11}

    def partial(text, **_):
        backend.sent.append(("type", text))
        return tool.ActionResult(ok=True, action="type_text", code="type_text_incomplete", meta=counts, **status)

    monkeypatch.setattr(backend, "type_text", partial)
    steps = [{"action": "type", "text": "hello world"}, {"action": "click", "element": 3}]
    out = json.loads(tool._dispatch(backend, "run_steps", {"steps": steps}))
    assert backend.sent == [("type", "hello world")]
    assert out["failed_step"] == 1 and out["steps"][0]["meta"] == counts
    assert out["verdict"]["decision"] == "verify_fresh_state"
