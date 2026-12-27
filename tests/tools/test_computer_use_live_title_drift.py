"""A live program stopped by title drift keeps what its finished segments read, and nothing else.

Runs through ``handle_computer_use`` with real QuickJS, approval gate and desktop lease. Only the window is synthetic.
"""
import json
from dataclasses import replace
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


SINGLE = {
    "click": {"action": "click", "coordinate": [1, 1], "capture_after": True},
    "wait": {"action": "wait", "seconds": 0, "capture_after": True},
    "batch": {"action": "run_steps", "steps": [{"action": "click", "coordinate": [1, 1]}], "capture_after": True},
    "exact capture": {"action": "capture", "mode": "ax", "pid": 41, "window_id": 12},
    "app capture": {"action": "capture", "mode": "ax", "app": "Records"},
}


NEXT = {
    "program": {"action": "program", "code": "click(1,1)"},
    "run_steps": {"action": "run_steps", "steps": [{"action": "wait", "seconds": 0}, {"action": "click", "coordinate": [1, 1]}]},
}


def single(args):
    return json.loads(tool.handle_computer_use(args, session_id=SESSION))


@pytest.mark.parametrize("drift", ["never", "after the frame", "while the frame is taken", "during approval"])
@pytest.mark.parametrize("then", NEXT.values(), ids=NEXT)
@pytest.mark.parametrize("action", SINGLE.values(), ids=SINGLE)
def test_sequence_checks_the_title_behind_any_frame(window, action, then, drift):
    """The frame may come from outside ``program``. Its window must still carry that title when a sequence starts."""
    if drift == "while the frame is taken":
        window.on[f"capture {window.captures + 1}"] = rename(window)
    assert "error" not in single(action)
    if drift == "after the frame":
        rename(window)()
    if drift == "during approval":
        window.on[f"prompt {window.prompts + 1}"] = rename(window)
    before = window.clicks
    result = single(then)
    assert (result["ok"], window.clicks - before) == ((True, 1) if drift == "never" else (False, 0))


@pytest.mark.parametrize("then", NEXT.values(), ids=NEXT)
@pytest.mark.parametrize("shown, passes", [("Records (edited)", True), ("Records", False), ("Records (edited) - App", False)],
                         ids=["new page", "old page", "other format"])
def test_title_changed_between_the_list_and_the_frame(window, monkeypatch, shown, passes, then):
    """What the frame shows decides, if the lists can confirm its title."""
    take = window.capture
    monkeypatch.setattr(window, "capture", lambda **kw: replace(take(**kw), window_title=shown))
    window.on[f"capture {window.captures + 1}"] = rename(window)
    assert "error" not in single(SINGLE["exact capture"])
    assert (single({**then, "capture_after": False})["ok"], window.clicks) == ((True, 1) if passes else (False, 0))


@pytest.mark.parametrize("then", NEXT.values(), ids=NEXT)
def test_a_differently_formatted_frame_title_stops_nothing(window, monkeypatch, then):
    take = window.capture
    monkeypatch.setattr(window, "capture", lambda **kw: replace(take(**kw), window_title="Records - App"))
    assert "error" not in single(SINGLE["exact capture"])
    assert single({**then, "capture_after": False})["ok"] and window.clicks == 1


def test_batch_may_change_the_title_itself(window):
    window.on["click 1"] = rename(window)
    assert "error" not in single(SINGLE["exact capture"])
    result = single({"action": "run_steps", "steps": [{"action": "click", "coordinate": [1, 1]}] * 3})
    assert result["ok"] and window.clicks == 3


@pytest.mark.parametrize("drift", [False, True])
def test_batch_reaches_a_window_minimized_since_the_capture(window, monkeypatch, drift):
    assert "error" not in single(SINGLE["exact capture"])
    monkeypatch.setattr(window, "list_windows", list)
    if drift:
        rename(window)()
    assert (single(NEXT["run_steps"])["ok"], window.clicks) == ((False, 0) if drift else (True, 1))


@pytest.mark.parametrize("then", NEXT.values(), ids=NEXT)
@pytest.mark.parametrize("drift", [False, True])
@pytest.mark.parametrize("listing", ["past the cap", "unlisted at capture", "never listed", "unreadable"])
def test_window_the_list_does_not_show(window, monkeypatch, listing, drift, then):
    """Compare whatever title is known, and keep driving a window that offers none."""
    def rows():
        if listing == "unreadable":
            raise RuntimeError("listing failed")
        others = [{"pid": 9, "window_id": n, "app_name": "Other", "title": "Other"} for n in range(100, 140)]
        hidden = listing == "never listed" or listing == "unlisted at capture" and window.captures == seen
        return others + ([] if hidden else [dict(window.row)])

    seen = window.captures
    monkeypatch.setattr(window, "list_windows", rows)
    assert "error" not in single(SINGLE["exact capture"])
    if drift:
        rename(window)()
    result = single({**then, "capture_after": False})
    stops = drift and (listing in ("past the cap", "unlisted at capture")
                       or listing == "never listed" and then["action"] == "run_steps")  # a batch also reads hidden windows
    assert (result["ok"], window.clicks) == ((False, 0) if stops else (True, 1))


@pytest.mark.parametrize("then", [*NEXT.values(), {"action": "program", "code": "live(function*(){click(1,1); yield refresh();})"}],
                         ids=[*NEXT, "live"])
@pytest.mark.parametrize("listing", ["works", "raises"])
@pytest.mark.parametrize("change, passes", [(None, True), ("before", False), ("approval", False), ("own click", True)])
def test_another_page_under_the_same_title(window, monkeypatch, change, passes, listing, then):
    """The page decides where it is known, even when the window list cannot be read. A sequence may load one itself."""
    def load():
        window.page = "page 2"

    def broken():
        raise RuntimeError("listing failed")

    window.page = "page 1"
    if listing == "raises":
        if then["code"].startswith("live") if "code" in then else False:
            pytest.skip("live refreshes need the window list")
        monkeypatch.setattr(window, "list_windows", broken)
    assert "error" not in single(SINGLE["exact capture"])
    if change == "before":
        load()
    if change == "approval":
        window.on[f"prompt {window.prompts + 1}"] = load
    if change == "own click":
        window.on["click 1"] = load
    assert (single({**then, "capture_after": False})["ok"], window.clicks) == ((True, 1) if passes else (False, 0))


def test_a_sequence_goes_on_across_the_page_it_loaded(window):
    window.page = "page 1"
    window.on["click 1"] = lambda: setattr(window, "page", "page 2")
    assert "error" not in single(SINGLE["exact capture"])
    assert single({"action": "run_steps", "steps": [{"action": "click", "coordinate": [1, 1]}] * 2})["ok"]
    assert "error" not in single(SINGLE["exact capture"])
    assert single({"action": "program", "code": "click(1,1);click(1,1)"})["ok"] and window.clicks == 4


INPUTS = {
    "click": {"action": "click", "coordinate": [1, 1]},
    "key": {"action": "key", "keys": "return"},
    "type": {"action": "type", "text": "yes"},
    "set_value": {"action": "set_value", "element": 1, "value": "yes"},
}


@pytest.fixture
def sent(window, monkeypatch):
    """Every input that reaches the driver; ``window.reply`` is its answer, ``on['sent 1']`` what it causes."""
    window.page, window.reply, log = "page 1", {"ok": True, "effect": "confirmed"}, []

    def driver(name):
        def send(*_, **__):
            log.append(name)
            window.fire(f"sent {len(log)}")
            return ActionResult(action=name, **window.reply)
        return send

    for name in ("click", "key", "type_text", "set_value"):
        monkeypatch.setattr(window, name, driver(name))
    return log


def load(window, page="page 2"):
    return lambda: setattr(window, "page", page)


@pytest.mark.parametrize("args", INPUTS.values(), ids=INPUTS)
@pytest.mark.parametrize("when, passes", [("never", True), ("before", False), ("approval", False), ("renamed", True)])
def test_single_input_reaches_only_the_captured_page(window, sent, args, when, passes):
    assert "error" not in single(SINGLE["exact capture"])
    if when == "before":
        load(window)()
    if when == "approval":
        window.on[f"prompt {window.prompts + 1}"] = load(window)
    if when == "renamed":  # a page may retitle itself all the time; it is still the page
        rename(window)()
    result = single(args)
    assert (result["ok"], len(sent)) == ((True, 1) if passes else (False, 0))
    if not passes:
        assert result["code"] == "stale_page" and single(args)["code"] == "stale_page"  # until the next capture
        assert "error" not in single(SINGLE["exact capture"]) and single(args)["ok"]


def test_single_inputs_go_on_across_the_page_they_loaded(window, sent):
    window.on["sent 1"] = load(window)
    assert "error" not in single(SINGLE["exact capture"])
    assert all(single(INPUTS[name])["ok"] for name in ("key", "type", "click")) and len(sent) == 3


@pytest.mark.parametrize("reply, kept", [
    ({"ok": False, "code": "background_unavailable"}, True), ({"ok": True, "effect": "suspected_noop"}, True),
    ({"ok": True, "effect": "unverifiable"}, False),
], ids=["refused", "no-op", "delivered"])
def test_an_input_that_did_not_land_leaves_the_page_check_in_place(window, sent, reply, kept):
    assert "error" not in single(SINGLE["exact capture"])
    window.reply = reply
    single(INPUTS["click"])
    load(window)()
    assert (single(INPUTS["click"]).get("code") == "stale_page") is kept and len(sent) == (1 if kept else 2)


@pytest.mark.parametrize("other", [False, True])
def test_focusing_the_same_window_keeps_the_page_check(window, sent, monkeypatch, other):
    def focus(app, raise_window=False):
        window._set_active_target({"pid": 41, "window_id": 13 if other else 12})
        return ActionResult(True, "focus_app")

    monkeypatch.setattr(window, "focus_app", focus)
    assert "error" not in single(SINGLE["exact capture"])
    load(window)()
    assert single({"action": "focus_app", "app": "Records"})["ok"]
    assert (single(INPUTS["click"]).get("code") == "stale_page") is not other
    assert "error" in single(NEXT["run_steps"])  # a sequence still needs its own capture


@pytest.mark.parametrize("handed_back", [False, True])
def test_takeover_during_the_page_check_sends_nothing(window, sent, monkeypatch, handed_back):
    def shows(target, page):
        lease.acquire("viewer")
        if handed_back:
            lease.release("viewer")
        return True

    assert "error" not in single(SINGLE["exact capture"])
    monkeypatch.setattr(window, "still_shows", shows)
    assert single(INPUTS["click"])["code"] == "human_has_control" and not sent
