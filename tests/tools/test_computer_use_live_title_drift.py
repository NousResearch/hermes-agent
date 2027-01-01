"""A live program stopped by title drift keeps what its finished segments read, and nothing else.

Runs through ``handle_computer_use`` with real QuickJS, approval gate and desktop lease. Only the window is synthetic.
"""
import json
import threading
from types import SimpleNamespace

import pytest

from bots.desktop import lease
from tools import context
from tools.computer_use import cua_backend_device, program, tool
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


@pytest.mark.parametrize("event", ["click 1", "capture 2", "click 2"])
def test_interrupt_preserves_completed_inputs_without_resuming(window, event):
    window.on[event] = lambda: context.set_interrupt(True)
    try:
        result = call("""live(function*(){
            click(1,1); yield refresh();
            if (find(/^value/).length) { click(2,2); click(3,3); }
        })""", capture_after=False)
        expected = 2 if event == "click 2" else 1
        assert window.clicks == result["completed"] == expected
        assert result["runtime_reset"] and "interrupt" in result["error"].lower()
        assert result["live_ax_reads"] == (0 if event == "click 1" else 1)
        assert len(result["segments"]) == expected
    finally:
        context.set_interrupt(False)


@pytest.mark.parametrize("abandoned", [False, True])
def test_interrupt_during_backend_pre_input_read(window, monkeypatch, abandoned):
    window.page = "page 1"
    assert "error" not in act(CAPTURE)
    click = window.click
    captures = window.captures
    gone = threading.Event()

    def checked_click(**kwargs):
        window.page = "page 2"
        if abandoned:
            gone.set()
        else:
            context.set_interrupt(True)
        window.input_fence()
        return click(**kwargs)

    monkeypatch.setattr(window, "click", checked_click)
    try:
        with context.bound_call_abandoned(gone):
            result = call("click(1,1)")
        assert window.clicks == result["completed"] == 0
        assert "interrupt" in result["error"].lower()
    finally:
        context.set_interrupt(False)
    monkeypatch.setattr(window, "click", click)
    assert act(CLICK)["code"] == "stale_page"
    assert window.captures == captures and window.clicks == 0


@pytest.mark.parametrize("phase", ["refresh", "closing"])
def test_interrupted_capture_requires_new_observation(window, monkeypatch, phase):
    gone = threading.Event()
    capture = window.capture
    frames = []
    response = tool._capture_response

    def changed(**kwargs):
        cap = capture(**kwargs)
        cap.elements[1].label = "Delete"
        if phase == "refresh":
            context.set_interrupt(True)
        else:
            gone.set()
        return cap

    def record(cap, **kwargs):
        frames.append(cap)
        return response(cap, **kwargs)

    monkeypatch.setattr(tool, "_capture_response", record)
    monkeypatch.setattr(window, "capture", changed)
    try:
        with context.bound_call_abandoned(gone):
            if phase == "refresh":
                result = call("live(function*(){click(1,1); yield refresh(); click(2,2)})", capture_after=False)
            else:
                result = call("click(1,1)")
        assert result["completed"] == window.clicks == 1
        assert not frames
    finally:
        context.set_interrupt(False)
    monkeypatch.setattr(window, "capture", capture)
    batch = {"action": "run_steps", "steps": [{"action": "click", "element": 2}]}
    assert "error" in act(batch)
    assert window.clicks == 1
    assert "error" not in act(CAPTURE)
    assert act(batch)["completed"] == 1 and window.clicks == 2


def test_interrupt_during_failed_page_check_disarms_refresh(window, monkeypatch):
    window.page = "page 1"
    call("shot()")
    capture = window.capture

    def changed(**kwargs):
        cap = capture(**kwargs)
        cap.elements[1].label = "Delete"
        window.page = "page 2"
        context.set_interrupt(True)
        return cap

    monkeypatch.setattr(window, "capture", changed)
    try:
        result = call("live(function*(){yield refresh(); click(1,1)})", capture_after=False)
        assert "page changed" in result["error"]
    finally:
        context.set_interrupt(False)
    window.page = "page 1"
    assert "error" in act({"action": "run_steps", "steps": [{"action": "click", "element": 2}]})
    assert window.clicks == 0


def test_interrupted_drag_with_uncertain_down_releases_original_target(window, monkeypatch):
    sent = []

    def send(name, args):
        sent.append((name, args["window_id"]))
        if name == "mouse_button_down":
            window._set_active_target({"pid": 41, "window_id": 13})
            raise RuntimeError("lost button-down reply")
        return ActionResult(True, name)

    monkeypatch.setattr(window, "_action", send)
    monkeypatch.setattr(window, "_gesture_supported", lambda *_: True)
    with pytest.raises(RuntimeError, match="lost button-down reply"):
        window.drag_path([[1, 2], [3, 4]], lambda: None)
    assert sent == [("mouse_button_down", 12), ("mouse_button_up", 12)]


@pytest.mark.parametrize("stop", ["discovery", "environment"])
def test_interrupt_during_device_restart(window, monkeypatch, stop):
    sent = []
    armed = False

    def resolve():
        if armed and stop == "environment":
            context.set_interrupt(True)
        return env

    def execute(script, **kwargs):
        if kwargs["stdin_data"]:
            if armed and stop == "discovery":
                context.set_interrupt(True)
            click = {"name": "click", "inputSchema": {"properties": {"delivery_mode": {}}}}
            return {"output": json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"tools": [click]}})}
        if " click " in script:
            sent.append("click")
        return {"returncode": 0, "output": json.dumps({"ok": True, "effect": "confirmed"})}

    env = SimpleNamespace(execute=execute)
    session = cua_backend_device._DeviceCuaSession(resolve, "/tmp", "standard")
    session.set_transport_reset_callback(window._handle_transport_reset)
    session.start()
    session._started = stop != "discovery"
    monkeypatch.setattr(window, "_session", session)
    monkeypatch.setattr(window, "click", CuaDriverBackend.click.__get__(window))
    batch = {"action": "run_steps", "steps": [CLICK], "delivery_mode": "foreground"}
    try:
        armed = True
        stopped = act(batch)
    finally:
        armed = False
        context.set_interrupt(False)
    assert not sent
    assert stopped["completed"] == 0 and "interrupt" in stopped["error"].lower()
    if stop == "discovery":
        assert act(batch)["completed"] == 0 and not sent
    assert "error" not in act(CAPTURE)
    fresh = act(batch)
    assert fresh["completed"] == 1, fresh
    assert act(CLICK)["ok"]
    assert sent == ["click", "click"]


def _record_recovery(window, monkeypatch, case):
    session = window._session
    attempts, delivered = [], []

    def send(name, timeout):
        attempts.append(name)
        if name == "start_session":
            if case == "takeover":
                lease.acquire("viewer")
            if case != "normal":
                context.set_interrupt(True)
        elif case == "unknown":
            raise TimeoutError()
        elif name in {"click", "mouse_drag", "bring_to_front", case} and "start_session" not in attempts:
            return {"isError": True, "data": "Session has ended. Call start_session."}
        else:
            delivered.append(name)
        return {"isError": False, "data": "", "structuredContent": {"effect": "confirmed"}}

    monkeypatch.setattr(session, "_bridge", SimpleNamespace(run=send))
    monkeypatch.setattr(session, "_call_tool_async", lambda name, args: name)
    monkeypatch.setattr(session, "_started", case != "inactive")
    monkeypatch.setattr(session, "start", lambda: setattr(session, "_started", True))
    monkeypatch.setattr(session, "_declared_session_id", "recording")
    monkeypatch.setattr(session, "supports_input_property", lambda *_: True)
    monkeypatch.setattr(window, "gesture_focused", lambda target: True)
    monkeypatch.setattr(window, "_gesture_supported", lambda *_: True)
    return attempts, delivered


@pytest.mark.parametrize("case", ["move_cursor", "mouse_button_down"])
def test_interrupt_during_session_recovery_before_gesture(window, monkeypatch, case):
    attempts, delivered = _record_recovery(window, monkeypatch, case)
    window.page = "page 1"
    assert "error" not in act(CAPTURE)
    monkeypatch.setattr(window._session, "supports_input_value", lambda *_: True)
    monkeypatch.setattr(window, "click", CuaDriverBackend.click.__get__(window))
    gesture = {"action": "move", "coordinate": [1, 2]} if case == "move_cursor" else {
        "action": "drag", "path": [[1, 2], [3, 4]]}
    try:
        result = act({"action": "run_steps", "steps": [gesture], "delivery_mode": "foreground"})
    finally:
        context.set_interrupt(False)
    assert result["completed"] == 0 and "interrupt" in result["error"].lower()
    assert attempts == [case, "start_session"]
    window.page = "page 2"
    act(CLICK)
    assert not delivered


@pytest.mark.parametrize("case", ["ended", "inactive", "normal", "takeover", "unknown", "drag", "bind"])
def test_interrupt_during_session_recovery(window, monkeypatch, case):
    attempts, delivered = _record_recovery(window, monkeypatch, case)
    window.on["click 1"] = lambda: monkeypatch.setattr(window, "click", CuaDriverBackend.click.__get__(window))
    step = {"action": "drag", "path": [[1, 2], [3, 4]]} if case == "drag" else CLICK
    try:
        if case == "bind":
            result = call("bind(41,12)")
            assert attempts == ["bring_to_front", "start_session"] and not delivered
            assert result["completed"] == 0 and "interrupt" in result["observation_error"].lower()
            return
        result = act({"action": "run_steps", "steps": [CLICK, step], "delivery_mode": "foreground"})
    finally:
        context.set_interrupt(False)
    assert window.clicks == 1
    if case == "unknown":
        assert attempts == ["click"] and result["completed"] == 1
        assert result["steps"][-1]["code"] == "timeout_outcome_unknown"
    elif case == "normal":
        assert attempts == ["click", "start_session", "click"] and delivered == ["click"]
        assert result["completed"] == 2
    else:
        assert "start_session" in attempts
        assert delivered == (["mouse_button_down", "mouse_button_up"] if case == "drag" else [])
        if case == "takeover":
            assert result["code"] == "human_has_control"
        else:
            assert result["completed"] == 1 and result["failed_step"] == 2
            assert "interrupt" in result["error"].lower() and "do not replay" in result["error"].lower()


@pytest.mark.parametrize("action", ["click", "move"])
@pytest.mark.parametrize("stop", ["interrupt", "abandoned", "analysis", "takeover", "normal"])
def test_interrupt_during_final_queued_capture(window, monkeypatch, action, stop):
    gone = threading.Event()
    capture = window.capture
    sent, analyzed = [], []
    first_frame = window.captures + 1

    def record(name, args):
        sent.append(name)
        return ActionResult(True, name, effect="confirmed")

    def frame(**kwargs):
        cap = capture(**kwargs)
        cap.mode, cap.png_b64 = "som", "YWJj"
        cap.elements[1].label = "Delete"
        if window.captures != first_frame:
            return cap
        if stop == "abandoned":
            gone.set()
        elif stop in {"interrupt", "takeover"}:
            context.set_interrupt(True)
            if stop == "takeover":
                lease.acquire("viewer")
        return cap

    def analyze(*args, **kwargs):
        analyzed.append(True)
        if stop == "analysis":
            gone.set()
        return json.dumps({"vision_analysis": "frame"})

    monkeypatch.setattr(window, "gesture_focused", lambda target: True)
    monkeypatch.setattr(window, "_gesture_supported", lambda *_: True)
    monkeypatch.setattr(window._session, "supports_input_value", lambda *_: True)
    monkeypatch.setattr(window, "_action", record)
    monkeypatch.setattr(window, "capture", frame)
    monkeypatch.setattr(tool, "_persist_capture_image", lambda cap: None)
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: True)
    monkeypatch.setattr(tool, "_route_capture_through_aux_vision", analyze)
    step = {"action": action, "coordinate": [1, 2]}
    try:
        with context.bound_call_abandoned(gone):
            result = act({"action": "run_steps", "steps": [step], "delivery_mode": "foreground", "capture_after": True})
    finally:
        context.set_interrupt(False)
    assert window.clicks == int(action == "click") and sent == (["move_cursor"] if action == "move" else [])
    if stop == "takeover":
        assert result["code"] == "human_has_control" and not analyzed
        return
    assert result["completed"] == 1 and "failed_step" not in result
    if stop == "normal":
        assert result["vision_analysis"] == "frame"
        return
    assert analyzed == ([True] if stop == "analysis" else [])
    assert "vision_analysis" not in result and "interrupt" in result["observation_error"].lower()
    assert "error" in act({"action": "run_steps", "steps": [{"action": "click", "element": 2}]})
    assert window.clicks == int(action == "click")
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: False)
    fresh = tool.handle_computer_use({**CAPTURE, "mode": "som"}, session_id=SESSION)
    assert isinstance(fresh, dict) and fresh["_multimodal"]


def test_interrupted_frame_does_not_suppress_next_screenshot(window, monkeypatch):
    capture = window.capture

    def with_image(**kwargs):
        cap = capture(**kwargs)
        cap.mode, cap.png_b64 = "som", "YWJj"
        return cap

    def analyze(*args, **kwargs):
        context.set_interrupt(True)
        return json.dumps({"vision_analysis": "discarded"})

    monkeypatch.setattr(window, "capture", with_image)
    monkeypatch.setattr(tool, "_persist_capture_image", lambda cap: None)
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: True)
    monkeypatch.setattr(tool, "_route_capture_through_aux_vision", analyze)
    try:
        result = call("click(1,1)")
        assert result["completed"] == window.clicks == 1 and "discarded" not in str(result)
    finally:
        context.set_interrupt(False)
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: False)
    frame = tool.handle_computer_use({**CAPTURE, "mode": "som"}, session_id=SESSION)
    assert isinstance(frame, dict) and frame["_multimodal"]


@pytest.mark.parametrize("retitled", [False, True])
def test_interrupt_during_bound_press_disarms_unseen_controls(window, monkeypatch, retitled):
    window.page = "page 1"
    assert "error" not in act(CAPTURE)
    sent = []

    def capture_for_press(**kwargs):
        cap = window.capture(mode="ax")
        cap.elements[0].label, cap.elements[1].label = "Ready", "Delete"
        window._snapshot_tokens = {1: "ready", 2: "delete"}
        for row in cap.elements:
            row.element_token = window._snapshot_tokens[row.index]
        if retitled:
            cap.window_title = "Edited"
            window.page = "page 2"
        context.set_interrupt(True)
        return cap

    def record(name, args):
        sent.append((name, args.get("element_token")))
        return {"data": "", "isError": False, "structuredContent": {}}

    monkeypatch.setattr(window, "capture_for_press", capture_for_press)
    monkeypatch.setattr(window, "click", CuaDriverBackend.click.__get__(window))
    monkeypatch.setattr(window._session, "supports_input_property", lambda *_: True)
    monkeypatch.setattr(window._session, "call_tool", record)
    try:
        result = call('bindApp().press("Ready")')
        assert result["completed"] == 0 and not sent
        assert ("changed" if retitled else "interrupt") in result["error"].lower()
    finally:
        context.set_interrupt(False)
    act({"action": "click", "element": 2})
    act(CLICK)
    assert not sent
    assert "error" not in act(CAPTURE)
    act(CLICK)
    assert sent == [("click", None)]


@pytest.mark.parametrize("code", ["shot()", "refresh()", "bind(41,12)"])
def test_interrupted_observation_does_not_claim_success(window, code, monkeypatch):
    before = window.captures
    raised = []

    def raise_window(**target):
        raised.append(target)
        return ActionResult(True, "bring_to_front")

    monkeypatch.setattr(window, "bring_to_front", raise_window)
    try:
        context.set_interrupt(True)
        result = call(code)
        assert not raised
        assert not result.get("ok") and "interrupt" in result["observation_error"].lower()
        assert "bound" not in result and window.captures == before
    finally:
        context.set_interrupt(False)
    assert "error" not in call("shot()") and window.captures == before + 1


@pytest.mark.parametrize("during", ["focus", "capability", "takeover"])
def test_interrupt_during_hover_checks(window, monkeypatch, during):
    window.page = "page 1"
    assert "error" not in act(CAPTURE)
    moves = []

    probes = []

    def check(stage):
        probes.append(stage)
        if during == "takeover" and probes.count("focus") == 2:
            lease.acquire("viewer")
        if stage == during:
            context.set_interrupt(True)
        return True

    monkeypatch.setattr(window, "gesture_focused", lambda target: check("focus"))
    monkeypatch.setattr(window, "_gesture_supported", lambda *_: True)
    monkeypatch.setattr(window._session, "supports_input_value", lambda *_: check("capability"))
    monkeypatch.setattr(window, "_action", lambda name, args: moves.append(name))
    try:
        result = call("move(1,1)", capture_after=False)
        if during == "takeover":
            assert result["code"] == "human_has_control" and not moves
            return
        assert not moves and result["completed"] == 0
        assert "interrupt" in result["error"].lower()
    finally:
        context.set_interrupt(False)
    window.page = "page 2"
    assert act(CLICK)["code"] == "stale_page"


@pytest.mark.parametrize(("before_down", "release_ok"), [(True, True), (False, True), (False, False)])
def test_interrupted_drag_preserves_page_until_button_down(window, monkeypatch, before_down, release_ok):
    window.page = "page 1"
    assert "error" not in act(CAPTURE)
    sent = []

    def supported(*_):
        if before_down:
            context.set_interrupt(True)
        return True

    def record(name, args):
        sent.append(name)
        if name == "mouse_button_down":
            context.set_interrupt(True)
        return ActionResult(name != "mouse_button_up" or release_ok, name)

    monkeypatch.setattr(window, "gesture_focused", lambda target: True)
    monkeypatch.setattr(window, "_gesture_supported", supported)
    monkeypatch.setattr(window, "_action", record)
    try:
        result = call("drag([[1,2],[3,4],[5,6]])", capture_after=False)
        assert result["completed"] == 0 and "interrupt" in result["error"].lower()
        assert ("may still be held" in result["error"]) == (not release_ok)
        assert sent == ([] if before_down else ["mouse_button_down", "mouse_button_up"])
    finally:
        context.set_interrupt(False)
    if before_down:
        window.page = "page 2"
        assert act(CLICK)["code"] == "stale_page"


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
