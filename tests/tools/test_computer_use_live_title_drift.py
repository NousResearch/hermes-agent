"""A live program stopped by title drift keeps what its finished segments read, and nothing else.

Runs through ``handle_computer_use`` with real QuickJS, approval gate and desktop lease. Only the window is synthetic.
"""
import json
from types import SimpleNamespace

import pytest

from bots.desktop import lease
from browser.screen import lease as screen_lease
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
        self.page = None  # most apps cannot tell
        self.on, self.clicks, self.prompts, self.captures, self.waits = {}, 0, 0, 0, 0

    def fire(self, event):
        self.on.get(event, lambda: None)()

    def start(self):
        pass

    def stop(self):
        self.notebook.close()

    def list_windows(self):
        return [dict(self.row)] if self.row else []

    def list_all_windows(self):
        return [dict(self.row)] if self.row else []

    def page_shown(self, target):
        return self.page and (("bus", "frame", (self.page,)),)

    def still_shows(self, target, page):
        return page == self.page_shown(target)

    def focused_dialog(self, target):
        return None

    def sequence_blocked(self, target, *, foreground):
        return False

    def capture(self, mode="som", app=None, pid=None, window_id=None):
        self.captures += 1
        self.capture_listing = [] if pid else self.list_windows()  # as the real capture: only a lookup lists, and first
        self.fire(f"capture {self.captures}")
        self.capture_page = self.page_shown(None)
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


CAPTURE = {"action": "capture", "mode": "ax", "pid": 41, "window_id": 12}
CLICK = {"action": "click", "coordinate": [1, 1]}
FIRST = {
    "click": CLICK,
    "run_steps": {"action": "run_steps", "steps": [{"action": "wait", "seconds": 0}, CLICK]},
    "program": {"action": "program", "code": "click(1,1)"},
}


def act(args):
    return json.loads(tool.handle_computer_use(args, session_id=SESSION))


def load(window, page):
    return lambda: setattr(window, "page", page)


def test_browser_handback_invalidates_a_sequence_only_on_the_shared_screen(window):
    """The same window and title may now show a different form at the captured coordinates."""
    screen_lease.acquire("viewer", shared_display=False)
    try:
        assert act(FIRST["run_steps"])["ok"]
    finally:
        screen_lease.release("viewer")
    assert "error" not in act(CAPTURE)
    screen_lease.acquire("viewer", shared_display=True)
    screen_lease.release("viewer")
    refused = act(FIRST["run_steps"])
    assert refused["completed"] == 0 and window.clicks == 1
    assert "error" not in act(CAPTURE)
    assert act(FIRST["run_steps"])["ok"] and window.clicks == 2


@pytest.mark.parametrize("known", [True, False], ids=["page", "title only"])
@pytest.mark.parametrize("first", FIRST.values(), ids=FIRST)
def test_the_first_input_after_a_capture_needs_what_was_captured(window, first, known):
    """Changed before the call or during approval: nothing is sent until the next capture. A known page decides alone,
    except that a program still compares titles. Without one, a single input has nothing to compare."""
    window.page = "page 1" if known else None
    change = load(window, "page 2") if known else rename(window)
    stops = known or first is not CLICK
    for when in ("before", "approval"):
        window.row["title"], window.clicks = "Records", 0
        window.page = window.page and "page 1"
        assert "error" not in act(CAPTURE)
        if when == "before":
            change()
        else:
            window.on[f"prompt {window.prompts + 1}"] = change
        assert (act(first)["ok"], window.clicks) == ((False, 0) if stops else (True, 1))
        assert "error" not in act(CAPTURE) and act({**first, "capture_after": False})["ok"] or not known


def test_a_known_page_may_retitle_itself_and_inputs_may_load_another(window):
    window.page = "page 1"
    for first in (CLICK, {"action": "run_steps", "steps": [CLICK, CLICK]}, {"action": "program", "code": "click(1,1);click(1,1)"}):
        window.on[f"click {window.clicks + 1}"] = load(window, f"page {window.clicks + 2}")
        assert "error" not in act(CAPTURE)
        rename(window, title=f"({window.clicks}) Records")()
        assert act(first)["ok"] and act(CLICK)["ok"]
    assert window.clicks == 8


def test_an_input_that_did_not_land_leaves_the_page_check_in_place(window, monkeypatch):
    window.page = "page 1"
    assert "error" not in act(CAPTURE)
    monkeypatch.setattr(window, "click", lambda **_: ActionResult(False, "click", code="background_unavailable"))
    assert not act(CLICK)["ok"]
    load(window, "page 2")()
    assert act(CLICK)["code"] == "stale_page"


@pytest.mark.parametrize("code", ["click(1,1); yield refresh();", "yield refresh(); click(1,1);", "wait(1); yield refresh(); click(1,1);"])
@pytest.mark.parametrize("page, now, passes", [(None, None, False), ("page 1", "page 1", True), ("page 1", "page 2", False)],
                         ids=["unknown", "same", "other"])
def test_a_live_program_without_shot_needs_the_captured_page(window, code, page, now, passes):
    """Its refresh would take in whatever page is there, so an equal title is not enough."""
    window.page = page
    assert "error" not in act(CAPTURE)
    load(window, now)()
    result = call("live(function*(){" + code + "})")
    assert (result["ok"], window.clicks) == ((True, 1) if passes else (False, 0))
    if page is None:
        assert "shot()" in result["error"]
        assert call("live(function*(){" + code + "})")["ok"]  # that refusal took its own shot


REFRESH_FIRST = {"plain": "yield refresh();", "wait": "wait(1); yield refresh();", "label": "yield refresh('Ready');",
                 "twice": "yield refresh(); yield refresh();"}


@pytest.mark.parametrize("reads", REFRESH_FIRST.values(), ids=REFRESH_FIRST)
def test_a_refresh_before_any_input_must_still_show_the_page_from_shot(window, reads):
    """Otherwise the refresh takes in the other page, and the click is then compared with that one."""
    window.page = "page 1"
    call("shot()")
    window.on["wait 1" if "Ready" in reads else f"capture {window.captures + reads.count('refresh')}"] = load(window, "page 2")
    result = call("live(function*(){" + reads + "emit(1); click(1,1)})", capture_after=False)
    assert "page changed" in result["error"] and "output" not in result
    assert act(CLICK)["code"] == "stale_page" and window.clicks == 0


def test_a_live_program_may_load_another_page_itself(window):
    window.page = "page 1"
    call("shot()")
    window.on["click 1"] = load(window, "page 2")
    assert call("live(function*(){yield refresh(); click(1,1); yield refresh(); click(1,1)})")["ok"] and window.clicks == 2


@pytest.mark.parametrize("look, landed", [(CAPTURE, 2), ({"action": "program", "code": "shot()"}, 1)], ids=["capture", "shot"])
def test_a_program_may_retitle_an_ordinary_window_itself(window, look, landed):
    """An unsaved marker after the first key is its own doing. Only after shot() is each input compared."""
    act(look)
    window.on["click 1"] = rename(window)
    result = call("click(1,1);click(1,1)")
    assert (result["ok"], result["completed"], window.clicks) == (landed == 2, landed, landed)
