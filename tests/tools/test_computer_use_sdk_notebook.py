"""A non-cua backend opts into the notebook actions through the SDK.

``ComputerUseBackend.create_notebook()`` returns the SDK's ``Notebook``; ``run_steps`` and ``program``
then run through ``handle_computer_use`` against that backend, which never sets the cua-only
``_last_target`` attribute and reports its target only through the public ``input_target()``.
"""
import json

import pytest

from bots.desktop import lease
from hermes_sdk.providers import Notebook as SdkNotebook
from tools.computer_use import program, tool
from tools.computer_use.backend import ActionResult, CaptureResult, ComputerUseBackend, UIElement
from tools.computer_use.notebook import Notebook

SESSION = "sdk-notebook"


class SdkWindow(ComputerUseBackend):
    """A minimal third-party backend: SDK Notebook, public input_target(), no cua internals."""

    def __init__(self):
        self.calls, self.prompts, self._target, self._app = [], 0, None, None

    def start(self):
        pass

    def stop(self):
        book = getattr(self, "notebook", None)
        if book is not None:
            book.close()

    def is_available(self):
        return True

    def create_notebook(self):
        return SdkNotebook()

    def input_target(self):
        target = self._target or {}
        return {"app": self._app, "pid": target.get("pid"), "window_id": target.get("window_id")}

    def list_windows(self):
        return [{"pid": 41, "window_id": 12, "app_name": "Records", "title": "Records"}]

    def list_apps(self):
        return [{"name": "Records", "pid": 41, "running": True}]

    def capture(self, mode="som", app=None, pid=None, window_id=None):
        self._target, self._app = {"pid": 41, "window_id": 12}, "Records"
        rows = [UIElement(1, "button", "Save", (2, 2, 9, 9)), UIElement(2, "text", "value 0", (2, 12, 9, 9))]
        return CaptureResult(mode, 100, 100, elements=rows, app="Records", window_title="Records")

    def click(self, **kw):
        self.calls.append(("click", kw))
        return ActionResult(True, "click", effect="confirmed")

    def type_text(self, text, **kw):
        self.calls.append(("type", text))
        return ActionResult(True, "type_text")

    def key(self, keys, **kw):
        return ActionResult(True, "key")

    def drag(self, **kw):
        return ActionResult(True, "drag")

    def scroll(self, **kw):
        return ActionResult(True, "scroll")

    def set_value(self, value, element=None):
        return ActionResult(True, "set_value")

    def focus_app(self, app, raise_window=False):
        return ActionResult(True, "focus_app")


@pytest.fixture
def backend(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    window = SdkWindow()

    def answer(command, description, **_):
        window.prompts += 1
        return "once"

    monkeypatch.setattr(tool, "_new_backend", lambda mode: window)
    tool.set_approval_callback(answer)
    try:
        yield window
    finally:
        tool.release_computer_use_session(SESSION)
        tool.set_approval_callback(None)
        lease.release()


def call(args):
    return json.loads(tool.handle_computer_use(args, session_id=SESSION))


def capture():
    out = call({"action": "capture", "mode": "ax", "pid": 41, "window_id": 12})
    assert "error" not in out, out
    return out


def test_sdk_notebook_is_the_runtime_notebook():
    assert SdkNotebook is Notebook
    assert SdkWindow().create_notebook().__class__ is Notebook


def test_run_steps_runs_through_a_non_cua_backend(backend):
    capture()
    assert isinstance(backend.notebook, Notebook)  # installed by the dispatcher through create_notebook()
    out = call({"action": "run_steps", "steps": [{"action": "click", "element": 1}, {"action": "type", "text": "hi"}]})
    assert out.get("ok") is True and out.get("completed") == 2, out
    clicks = [kw for name, kw in backend.calls if name == "click"]
    assert clicks and clicks[0]["element"] == 1
    assert ("type", "hi") in backend.calls


@pytest.mark.skipif(not program.available(), reason="requires quickjs-ng")
def test_program_runs_through_a_non_cua_backend(backend):
    capture()
    out = call({"action": "program", "code": "press(1); type('hi'); emit('done')"})
    assert out.get("ok") is True, out
    assert out.get("completed") == 2 and out.get("output") == ["done"]
    assert any(name == "type" and text == "hi" for name, text in backend.calls)
    clicks = [kw for name, kw in backend.calls if name == "click"]
    assert clicks and clicks[0]["element"] == 1


def test_backend_without_create_notebook_is_refused(backend):
    backend.create_notebook = lambda: None
    capture()
    out = call({"action": "run_steps", "steps": [{"action": "click", "element": 1}]})
    assert "error" in out and "notebook support" in out["error"]
    assert not backend.calls


def test_dispatcher_closes_the_adopted_notebook_on_stop(backend):
    capture()
    book = backend.notebook
    assert isinstance(book, Notebook) and book.target == {"pid": 41, "window_id": 12}
    book.state = {"kept": True}
    backend.stop = lambda: None  # only the dispatcher closes the notebook here
    tool.release_computer_use_session(SESSION)
    assert book.owner is None and book.target is None and book.state == {}
    assert "click" not in {name for name, _ in backend.calls}


def test_unsupported_notebook_operations_are_refused_not_raised(backend):
    capture()
    target = {"pid": 41, "window_id": 12}
    anchor = tool.lookup(backend.notebook.windows, target)
    # bind(..., foreground): needs bring_to_front
    out = json.loads(tool._bind_window(backend, {"action": "program", "delivery_mode": "foreground"},
                                       {"action": "bind", "pid": 41, "window_id": 12},
                                       lambda: None, SESSION, {}, []))
    assert "bring_to_front" in out["error"]
    # move()/drag-path gestures: need gesture_focused + move_cursor/drag_path
    for step in ({"action": "move", "coordinate": [4, 5]}, {"action": "drag", "path": [[1, 1], [2, 2]]}):
        out = json.loads(tool._send_step(backend, step, lambda: None, SESSION, False))
        assert out["ok"] is False and out["code"] == "unsupported_action" and "not supported" in out["error"]
    # label waits / live AX re-reads: need wait_for_label + read_ax
    with pytest.raises(ValueError, match="does not support"):
        tool._wait_projection(backend, target, anchor, "Ready", lambda: None)
    # bindApp().press(): needs capture_for_press
    backend.notebook.observed = True  # a live observation established the bound row
    out = tool._run_bound_press(backend, {"action": "program"}, backend.notebook.target,
                                {"action": "bound_press", "label": "Save", "window": anchor},
                                lambda: None, SESSION)
    assert "capture_for_press" in out["error"]
    assert not backend.calls
