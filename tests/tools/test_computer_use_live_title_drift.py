"""A live program stopped by title drift keeps what its finished segments read, and nothing else.

Runs through ``handle_computer_use`` with real QuickJS, approval gate and desktop lease. Only the window is synthetic.
"""
import json
from types import SimpleNamespace

import pytest

from bots.desktop import lease
from tools.computer_use import program, tool
from tools.computer_use.backend import ActionResult, CaptureResult, UIElement
from tools.computer_use.cua_backend import CuaDriverBackend

pytestmark = pytest.mark.skipif(not program.available(), reason="requires quickjs-ng")

SESSION = "title-drift"
# Each segment reports the value it read, then clicks. Three clicks, two refreshes.
LIVE = """live(function*(){
    const note = () => emit(find(/^value/)[0].label);
    note(); click(20,20); yield refresh(%s);
    note(); click(20,20); yield refresh(%s);
    note(); click(20,20);
})"""


class Window(CuaDriverBackend):
    """One in-memory window. ``on`` maps an event such as ``click 2`` to a change made at that moment."""

    def __init__(self):
        super().__init__()
        self.row = {"pid": 41, "window_id": 12, "app_name": "Records", "title": "Records"}
        self.on, self.clicks, self.prompts, self.captures, self.waits = {}, 0, 0, 0, 0

    def fire(self, event):
        self.on.get(event, lambda: None)()

    def start(self):
        pass

    def stop(self):
        self.notebook.close()

    def list_windows(self):
        return [dict(self.row)] if self.row else []

    def focused_dialog(self, target):
        return None

    def sequence_blocked(self, target, *, foreground):
        return False

    def capture(self, mode="som", app=None, pid=None, window_id=None):
        self.captures += 1
        self.fire(f"capture {self.captures}")
        self._set_active_target({"pid": 41, "window_id": 12})
        self._last_app = "Records"
        rows = [UIElement(1, "text", f"value {self.clicks}", (0, 0, 9, 9)), UIElement(2, "button", "Ready", (0, 9, 9, 9))]
        return CaptureResult("ax", 100, 100, elements=rows, app="Records", window_title="Records")

    def can_wait_for_label(self, **_):
        return True

    def wait_for_label(self, **_):
        self.waits += 1
        self.fire(f"wait {self.waits}")

    def read_ax(self, **_):
        return SimpleNamespace(capture=self.capture())

    def click(self, **_):
        self.clicks += 1
        self.fire(f"click {self.clicks}")
        return ActionResult(True, "click", effect="confirmed")


@pytest.fixture
def window(monkeypatch):
    backend = Window()
    backend.deny = set()

    def answer(command, description, **_):
        backend.prompts += 1
        backend.fire(f"prompt {backend.prompts}")
        return "deny" if backend.prompts in backend.deny else "once"

    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(tool, "_new_backend", lambda mode: backend)
    tool.set_approval_callback(answer)
    try:
        assert "error" not in call("shot()")
        yield backend
    finally:
        tool.release_computer_use_session(SESSION)
        lease.release()


def call(code, **extra):
    raw = tool.handle_computer_use({"action": "program", "code": code, **extra}, session_id=SESSION)
    return json.loads(raw)


def rename(window, **change):
    return lambda: window.row.update({"title": "Records (edited)", **change})


# The two reads of the window list: before any refresh, and again after a labelled wait.
@pytest.mark.parametrize(("label", "event"), [("", "click 2"), ("'Ready'", "wait 2")], ids=["refresh", "during-wait"])
@pytest.mark.parametrize("capture_after", [True, False])
def test_drift_seen_at_refresh_keeps_landed_segments(window, label, event, capture_after):
    window.on[event] = rename(window)
    result = call(LIVE % (label, label), capture_after=capture_after)
    assert result["partial_output"] == ["value 0", "value 1"]
    # Still a failure: nothing is resumed, replayed or committed.
    assert result["ok"] is False and result["runtime_reset"] is True and "output" not in result
    assert (result["completed"], window.clicks) == (2, 2)


def test_drift_seen_before_input_omits_the_unsent_segment(window):
    window.on["prompt 2"] = rename(window)
    result = call(LIVE % ("", ""))
    assert result["partial_output"] == ["value 0"]
    assert (result["completed"], window.clicks) == (1, 1)


def test_drift_inside_a_segment_omits_that_segment(window):
    window.on["click 2"] = rename(window)
    result = call("live(function*(){emit('one'); click(1,1); yield refresh(); emit('two'); click(1,1); click(1,1)})")
    assert result["partial_output"] == ["one"]
    assert (result["completed"], window.clicks) == (2, 2)


def test_target_moves_during_inventory(window):
    def listing():
        rename(window)()
        window._last_target = {"pid": 41, "window_id": 13}
        return [dict(window.row)]

    window.on["prompt 2"] = lambda: setattr(window, "list_windows", listing)
    result = call(LIVE % ("", ""), capture_after=False)
    assert not result["ok"] and "partial_output" not in result and window.clicks == 1


@pytest.mark.parametrize("pause", ["", "wait(1);"])
def test_read_only_or_wait_segment_does_not_confirm_a_stale_title(window, pause):
    rename(window)()
    result = call("live(function*(){emit(target.title);" + pause + "yield refresh();click(1,1)})")
    assert not result["ok"] and "partial_output" not in result and not window.clicks


def test_truncated_app_name_cannot_confirm_identity(window):
    window.row["app_name"] = "A" * 80 + "ONE"
    call("shot()")
    window.on["prompt 2"] = rename(window, app_name="A" * 80 + "TWO")
    result = call(LIVE % ("", ""))
    assert not result["ok"] and "partial_output" not in result and window.clicks == 1


def test_drift_before_any_segment_landed_has_nothing_to_keep(window):
    window.on["prompt 1"] = rename(window)
    result = call(LIVE % ("", ""))
    assert result["ok"] is False and window.clicks == 0
    assert "partial_output" not in result and "value 0" not in json.dumps(result.get("segments"))


@pytest.mark.parametrize("change", [{"app_name": "Mail"}, {"window_id": 13}, {"pid": 42}, None],
                         ids=["app", "window", "process", "closed"])
@pytest.mark.parametrize("event", ["click 2", "wait 2", "prompt 2"])
def test_another_window_is_not_title_drift(window, change, event):
    window.on[event] = rename(window, **change) if change else lambda: setattr(window, "row", None)
    label = "'Ready'" if event == "wait 2" else ""
    result = call(LIVE % (label, label))
    assert result["ok"] is False and "partial_output" not in result
    assert window.clicks == (1 if event == "prompt 2" else 2)


def test_moved_input_target_is_not_title_drift(window):
    def change():
        rename(window)()
        window._last_target = {"pid": 41, "window_id": 13}

    window.on["click 2"] = change
    result = call(LIVE % ("", ""))
    assert result["ok"] is False and "partial_output" not in result


@pytest.mark.parametrize("drift", [False, True])
def test_denied_input_keeps_nothing_even_if_the_title_also_changed(window, drift):
    window.deny = {2}
    if drift:
        window.on["prompt 2"] = rename(window)
    result = call(LIVE % ("", ""))
    assert result["ok"] is False and "partial_output" not in result
    assert (result["completed"], window.clicks) == (1, 1)


@pytest.mark.parametrize("handed_back", [False, True])
# click 2: with the drift itself. capture 3: the closing observation, after the drift was reported.
@pytest.mark.parametrize("event", ["click 2", "capture 3"])
def test_takeover_discards_everything(window, event, handed_back):
    def take_over():
        rename(window)()
        lease.acquire("viewer")
        if handed_back:
            lease.release("viewer")

    window.on["click 2"] = rename(window)
    window.on[event] = take_over
    result = call(LIVE % ("", ""))
    assert result["code"] == "human_has_control"
    assert "partial_output" not in result and "value" not in json.dumps(result)


def test_program_error_keeps_nothing(window):
    result = call("live(function*(){emit('one'); click(1,1); yield refresh(); throw Error('stop')})")
    assert result["ok"] is False and "partial_output" not in result


def test_finished_program_is_unchanged(window):
    result = call(LIVE % ("", ""))
    assert result["ok"] is True and result["output"] == ["value 0", "value 1", "value 2"]
    assert "partial_output" not in result and window.clicks == 3


SINGLE = {
    "click": {"action": "click", "coordinate": [1, 1], "capture_after": True},
    "wait": {"action": "wait", "seconds": 0, "capture_after": True},
    "batch": {"action": "run_steps", "steps": [{"action": "click", "coordinate": [1, 1]}], "capture_after": True},
    "exact capture": {"action": "capture", "mode": "ax", "pid": 41, "window_id": 12},
    "app capture": {"action": "capture", "mode": "ax", "app": "Records"},
}


@pytest.mark.parametrize("drift", ["never", "after the frame", "while the frame is taken"])
@pytest.mark.parametrize("action", SINGLE.values(), ids=SINGLE)
def test_program_checks_the_title_behind_any_frame(window, action, drift):
    """The frame may come from outside ``program``. Its window must still be the one shown when the next program runs."""
    if drift == "while the frame is taken":
        window.on[f"capture {window.captures + 1}"] = rename(window)
    assert "error" not in json.loads(tool.handle_computer_use(action, session_id=SESSION))
    if drift == "after the frame":
        rename(window)()
    before = window.clicks
    result = call("click(1,1)")
    assert (result["ok"], window.clicks - before) == ((True, 1) if drift == "never" else (False, 0))
