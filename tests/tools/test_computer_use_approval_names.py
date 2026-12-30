import json

import pytest

from bots.desktop import lease
from tests.computer_use_fakes import NoopBackend, reset_backend
from tools.computer_use import tool
from tools.computer_use.backend import CaptureResult, UIElement
from tools.computer_use.notebook import Notebook

_TARGET = {"pid": 41, "window_id": 12}
_SESSION = "names-session"


class _Desktop(NoopBackend):
    def __init__(self, *controls):
        super().__init__()
        self.notebook, self._last_target, self._last_app, self.controls = Notebook(), None, None, controls

    def _clear_active_target(self):
        self._last_target = None
        self.notebook.invalidate()

    def capture(self, **kw):
        self._last_target = dict(_TARGET)
        return CaptureResult(mode="ax", width=0, height=0, app="Shop", window_title="Cart", elements=[
            UIElement(index=i, role=role, label=label) for i, role, label in self.controls])

    def list_all_windows(self):
        return [{**_TARGET, "app_name": "Shop", "title": "Cart"}]

    list_windows = list_all_windows

    @property
    def inputs(self):
        return [(name, call.get("element")) for name, call in self.calls]


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(lease, "assert_agent_may_act", lambda: None)
    reset_backend()

    def answer(command, description, **kw):
        send.shown.append(command.removeprefix("computer_use: "))
        send.meanwhile()
        return "once"

    def send(desktop, args, session=_SESSION):
        monkeypatch.setattr(tool, "_new_backend", lambda *a, **kw: desktop)
        out = tool.handle_computer_use(args, session_id=session)
        return json.loads(out) if isinstance(out, str) else out

    send.shown, send.meanwhile = [], lambda: None
    tool.set_approval_callback(answer)
    yield send
    tool.set_approval_callback(None)
    reset_backend()


_CAPTURE = {"action": "capture", "mode": "ax"}


@pytest.mark.parametrize("args, shown", [
    ({"action": "click", "element": 14}, 'click element #14 "Place order" (button)'),
    ({"action": "click", "element": 0}, 'click element #0 (text field)'),
    ({"action": "click", "element": 14, "button": "right"}, 'click element #14 "Place order" (button) with the right button'),
    ({"action": "drag", "from_element": 14, "to_element": 0}, 'drag 14 "Place order" (button) → 0 (text field)'),
    ({"action": "set_value", "element": 0, "value": "tea"}, 'set_value element #0 (text field)'),
    ({"action": "run_steps", "steps": [{"action": "click", "element": 14}]}, 'click element #14 "Place order" (button)'),
    ({"action": "click", "element": 3}, "click element #3 (image)"),
], ids=["click", "index 0", "right button", "drag", "set_value", "run_steps", "no label"])
def test_the_prompt_names_the_control(ask, args, shown):
    desktop = _Desktop((14, "button", "Place order"), (0, "text field", "Search"), (3, "image", ""))
    ask(desktop, _CAPTURE)
    ask(desktop, args)
    assert ask.shown == [shown]


@pytest.mark.parametrize("role", ["AXTextField", "AXTextArea", "text", "password text", "document web", "Edit", "AXStaticText", "AXComboBox", ""])
def test_what_a_control_holds_never_reaches_the_prompt(ask, role):
    desktop = _Desktop((5, role, "hunter2 my private note"))
    ask(desktop, _CAPTURE)
    ask(desktop, {"action": "click", "element": 5})
    ask(desktop, {"action": "set_value", "element": 5, "value": "x"})
    assert len(ask.shown) == 2
    assert "hunter2" not in " ".join(ask.shown)


@pytest.mark.parametrize("role", ["AXButton", "push button", "Button", "AXMenuItem", "check box", "AXRadioButton", "page tab", "Hyperlink"])
def test_each_platforms_buttons_are_named(ask, role):
    desktop = _Desktop((1, role, "Pay"))
    ask(desktop, _CAPTURE)
    ask(desktop, {"action": "click", "element": 1})
    assert ask.shown == [f'click element #1 "Pay" ({role})']


@pytest.mark.parametrize("args, shown", [
    ({"action": "scroll", "element": 14, "direction": "down"}, "scroll down x3"),
    ({"action": "drag", "from_element": 14, "from_coordinate": [1, 2], "to_coordinate": [3, 4]}, "drag [1, 2] → [3, 4]"),
], ids=["scroll", "drag by position"])
def test_a_prompt_that_names_no_control_does_not_depend_on_the_capture(ask, args, shown):
    desktop = _Desktop((14, "button", "Place order"))
    ask(desktop, _CAPTURE)
    ask.meanwhile = lambda: tool._do_capture(desktop, "capture", {"mode": "ax"})
    result = ask(desktop, args)
    assert ask.shown == [shown]
    assert "changed during approval" not in json.dumps(result)


def test_a_programs_steps_are_named(ask):
    desktop = _Desktop((14, "button", "Place order"))
    ask(desktop, _CAPTURE)
    tool._program_batch(desktop, {"action": "program", "code": "x"}, desktop.notebook.target, [{"action": "click", "element": 14}])
    assert ask.shown == ['click element #14 "Place order" (button)']


def test_a_number_stays_a_number_before_a_capture_and_after_an_input_retires_it(ask):
    desktop = _Desktop((14, "button", "Place order"))
    ask(desktop, {"action": "click", "element": 14})
    ask(desktop, _CAPTURE)
    ask(desktop, {"action": "click", "element": 99})
    ask(desktop, {"action": "click", "element": 14})
    assert ask.shown == ["click element #14", "click element #99", "click element #14"]
    assert desktop.inputs == [("click", 14), ("click", 99), ("click", 14)]


def test_a_control_cannot_redraw_the_prompt(ask):
    desktop = _Desktop((1, "button", 'OK" (button)\n\x1b[2Kcomputer_use: wait \u202e' + "x" * 200))
    ask(desktop, _CAPTURE)
    ask(desktop, {"action": "click", "element": 1})
    [shown] = ask.shown
    assert shown.startswith('click element #1 "OK\\" (button) [2Kcomputer_use: wait xxx')
    assert shown.isprintable() and len(shown) < 100


def test_a_new_capture_while_the_person_reads_stops_the_click(ask):
    desktop = _Desktop((14, "button", "Cancel"))
    ask(desktop, _CAPTURE)

    def recapture():
        desktop.controls = ((14, "button", "Place order"),)
        tool._do_capture(desktop, "capture", {"mode": "ax"})

    ask.meanwhile = recapture
    result = ask(desktop, {"action": "click", "element": 14})
    assert ask.shown == ['click element #14 "Cancel" (button)']
    assert "changed during approval" in result["error"]
    assert desktop.inputs == []


def test_a_click_without_a_session_still_runs(ask):
    desktop = _Desktop((14, "button", "Place order"))
    ask(desktop, _CAPTURE, session=None)
    ask(desktop, {"action": "click", "element": 14}, session=None)
    assert ask.shown == ["click element #14"]
    assert desktop.inputs == [("click", 14)]
