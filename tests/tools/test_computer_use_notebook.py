"""Integration of the JS planner with real driver state (no live desktop needed)."""
import json

import pytest

from tools.computer_use import tool
from tools.computer_use.backend import CaptureResult, UIElement
from tools.computer_use.cua_backend import CuaDriverBackend


def test_program_snapshot_and_state_are_local_to_the_backend_and_lease():
    pytest.importorskip("quickjs")
    backend = CuaDriverBackend()
    other = CuaDriverBackend()
    target = {"pid": 41, "window_id": 12}
    cap = CaptureResult(mode="ax", width=0, height=0, elements=[UIElement(index=11, role="button", label="Save")])

    def capture(b, epoch):
        b.notebook.scope("session", epoch)
        b._set_active_target(target)
        tool._remember_capture(b, cap)

    def plan(code, b=backend):
        return json.loads(tool._dispatch(b, "program", {"code": code}, session_id="session"))

    capture(backend, 1)
    assert plan('state.n=find("Save")[0].index;emit(state.n)')["output"] == [11]
    assert "error" in plan('state.n=99;type("hi");key("alt+f4")')
    assert "error" in plan('state.n=99;step({action:"key",keys:"a",app:"other"})')
    assert "error" in plan('state.n=99;click(1,1);throw Error("stop")')
    assert plan('emit(state.n)')["output"] == [11]
    backend._last_app = "Editor"
    for invalid in ({"app": "Browser"}, {"window_id": 99}, {"pid": 73}, {"delivery_mode": "invalid"}):
        args = {"code": "state.n=99;emit(elements)", **invalid}
        result = json.loads(tool._dispatch(backend, "program", args, session_id="session"))
        assert "error" in result and "output" not in result
    assert plan('emit(state.n)')["output"] == [11]
    capture(other, 1)
    assert plan('emit(state.n ?? 0)', other)["output"] == [0]
    # Recapturing the same native IDs still retires the previously approved control indices.
    old = backend.notebook.target
    capture(backend, 1)
    assert not tool._still_bound(backend, old)
    assert tool._still_bound(backend, backend.notebook.target)
    assert "error" in json.loads(tool._do_capture(backend, "capture", {"mode": "invalid"}))
    assert backend._last_target is None
    assert "error" in plan('emit(state.n)')
    capture(backend, 2)
    assert plan('emit(state.n ?? 0)')["output"] == [0]
