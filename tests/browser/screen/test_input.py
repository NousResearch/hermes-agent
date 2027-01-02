"""Input as received by Chromium, including lifecycle events between CDP replies."""

import json
import threading
import time
from types import SimpleNamespace

import pytest

from browser.screen import input as screen_input, lease as screen_lease

_TARGET = ("ws://127.0.0.1:9222/browser", "tab")


class _Socket:
    def __init__(self):
        self.sent = []
        self.pending = []
        self.interrupt = None
        self.after_reply = False
        self.cleared = threading.Event()

    def send(self, wire):
        msg = json.loads(wire)
        self.sent.append(msg)
        if msg["method"] == "Emulation.clearDeviceMetricsOverride":
            self.cleared.set()

    def recv(self, timeout):
        if self.pending:
            event = self.pending.pop(0)
            return json.dumps(event if isinstance(event, dict) else {"method": event, "sessionId": "sid"})
        if not timeout:
            raise TimeoutError
        last = self.sent[-1]
        if self.interrupt and last["method"].startswith("Input."):
            event, self.interrupt = self.interrupt, None
            if self.after_reply:
                self.pending.append(event)
            else:
                return json.dumps(event if isinstance(event, dict) else {"method": event, "sessionId": "sid"})
        result = {"sessionId": "sid"} if last["method"] == "Target.attachToTarget" else {}
        return json.dumps({"id": last["id"], "result": result})

    def close(self):
        pass

    @property
    def inputs(self):
        return [msg["params"] for msg in self.sent if msg["method"].startswith("Input.")]


@pytest.fixture
def socket(monkeypatch):
    ws = _Socket()
    monkeypatch.setattr("websockets.sync.client.connect", lambda *args, **kwargs: ws)
    monkeypatch.setattr(screen_input, "_schedule_sweeper_locked", lambda: None)
    yield ws
    screen_input.close_target_sessions(*_TARGET)


def test_literal_keys_and_chords(socket):
    keys = [" ", "+", "Shift++", "Ctrl++", "Shift+Tab"]
    result = screen_input.dispatch_input(*_TARGET, [{"kind": "key", "key": k} for k in keys])
    assert result["sent"] == len(keys)
    assert [(e["key"], e.get("text"), e["modifiers"]) for e in socket.inputs[::2]] == [
        (" ", " ", 0), ("+", "+", 0), ("+", "+", 8), ("+", None, 2), ("Tab", None, 8),
    ]
    assert [e["key"] for e in socket.inputs[1::2]] == [" ", "+", "+", "+", "Tab"]


def test_hover_and_drag_split_across_requests(socket):
    for action in ("move", "down", "move", "up", "hover"):
        screen_input.dispatch_input(*_TARGET, [{"kind": "mouse", "action": action, "x": 20, "y": 30}])
    assert [(e["type"], e["buttons"]) for e in socket.inputs] == [
        ("mouseMoved", 0), ("mouseMoved", 0), ("mousePressed", 1),
        ("mouseMoved", 1), ("mouseReleased", 0), ("mouseMoved", 0),
    ]


def test_navigation_queued_between_requests_stops_the_next_batch_once(socket):
    screen_input.dispatch_input(*_TARGET, [{"kind": "key", "key": "Enter"}])
    socket.pending.extend(["Page.frameStartedLoading"] * 300 + ["Page.frameNavigated"])
    result = screen_input.dispatch_input(*_TARGET, [{"kind": "text", "text": "old page"}], check_focus=True)
    assert result["navigated"] and not result["focus_read"] and result["sent"] == 0
    screen_input.dispatch_input(*_TARGET, [{"kind": "text", "text": "new page"}])
    assert [e["text"] for e in socket.inputs if "type" not in e] == ["new page"]


@pytest.mark.parametrize("event, flag", [
    ("Page.javascriptDialogOpening", "blocked_by_dialog"),
    ("Page.frameNavigated", "navigated"),
])
@pytest.mark.parametrize("after_reply", [False, True])
def test_interrupt_during_mouse_down_stops_before_press(socket, event, flag, after_reply):
    socket.after_reply = after_reply
    socket.interrupt = event
    result = screen_input.dispatch_input(*_TARGET, [
        {"kind": "mouse", "action": "down", "x": 10, "y": 20},
        {"kind": "text", "text": "never sent"},
    ])
    assert result[flag] and result["sent"] == 1
    assert [e["type"] for e in socket.inputs] == ["mouseMoved"]


def test_idle_sweep_restores_expired_viewport_without_another_request(socket, tmp_path, monkeypatch):
    home = str(tmp_path.resolve())
    lease = screen_lease.acquire("viewer", profile_key=home, target_id="tab")
    try:
        screen_input.run_action(
            *_TARGET, "resize", {"width": 500, "height": 400}, home_key=home, lease_epoch=lease.epoch,
        )
        expired = lease.last_activity + lease.idle_timeout_s + 1
        monkeypatch.setattr(screen_lease, "time", SimpleNamespace(time=lambda: expired))
        idle = time.monotonic() + lease.idle_timeout_s + 1
        monkeypatch.setattr(screen_input, "time", SimpleNamespace(monotonic=lambda: idle))
        screen_input._sweep_idle_sessions()
        assert socket.cleared.wait(2)
        assert [m["method"] for m in socket.sent].count("Target.attachToTarget") == 1
    finally:
        screen_lease.release("viewer", profile_key=home)


def test_first_pointer_after_a_page_load_reaches_the_visible_page(socket):
    screen_input.dispatch_input(*_TARGET, [{"kind": "key", "key": "Enter"}])
    socket.pending.extend(["Page.frameStartedLoading"] * 300 + ["Page.frameNavigated"])
    result = screen_input.dispatch_input(*_TARGET, [{"kind": "click", "x": 21, "y": 42}])
    assert result["sent"] == 1 and not result["navigated"]
    assert socket.inputs[-1]["type"] == "mouseReleased"


def _dialog_signal(state):
    return {"method": "Runtime.bindingCalled", "sessionId": "sid",
            "params": {"name": "__hermesDialogSignal", "payload": state}}


@pytest.mark.parametrize("opened,closed", [
    ("Page.javascriptDialogOpening", "Page.javascriptDialogClosed"),
    (_dialog_signal("open"), _dialog_signal("closed")),
])
def test_followup_input_waits_for_dialog_close_without_reattaching(socket, opened, closed):
    socket.interrupt = opened
    click = [{"kind": "click", "x": 20, "y": 30}]
    assert screen_input.dispatch_input(*_TARGET, click)["blocked_by_dialog"]
    before = len(socket.sent)
    again = screen_input.dispatch_input(*_TARGET, click)
    assert again["blocked_by_dialog"] and not again["sent"]
    assert len(socket.sent) == before
    assert [m["params"] for m in socket.sent if m["method"] == "Emulation.setFocusEmulationEnabled"][-1] == {"enabled": False}
    socket.pending.append(closed)
    assert screen_input.dispatch_input(*_TARGET, click)["sent"] == 1


def test_dialog_after_click_reply_preserves_delivery_count(socket, monkeypatch):
    receive = socket.recv

    def open_after_release(timeout):
        reply = receive(timeout)
        if timeout and socket.sent[-1].get("params", {}).get("type") == "mouseReleased":
            socket.pending.append("Page.javascriptDialogOpening")
        return reply

    monkeypatch.setattr(socket, "recv", open_after_release)
    result = screen_input.dispatch_input(*_TARGET, [{"kind": "click", "x": 2, "y": 3}] * 2)
    assert result["sent"] == 1 and result["blocked_by_dialog"]
    assert [e["type"] for e in socket.inputs] == ["mouseMoved", "mousePressed", "mouseReleased"]


def test_focus_poll_cannot_consume_a_redirect_before_queued_text(socket):
    screen_input.dispatch_input(*_TARGET, [{"kind": "key", "key": "Enter"}])
    socket.pending.append("Page.frameNavigated")
    screen_input.run_action(*_TARGET, "focused_field", {}, home_key="profile")
    result = screen_input.dispatch_input(*_TARGET, [{"kind": "text", "text": "old field"}])
    assert result["sent"] == 0 and result["navigated"]
    assert all(e.get("text") != "old field" for e in socket.inputs)
