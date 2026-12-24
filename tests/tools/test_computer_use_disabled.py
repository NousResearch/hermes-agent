"""A program must be able to see that a control is disabled."""
from types import SimpleNamespace

import pytest

from tools.computer_use import program, tool
from tools.computer_use.backend import CaptureResult
from tools.computer_use.cua_backend_parse import _parse_elements_from_structured
from tools.computer_use.notebook import Notebook


@pytest.mark.skipif(not program.available(), reason="requires quickjs-ng")
@pytest.mark.parametrize("state,shown", [({"enabled": False}, False), ({"enabled": True}, None), ({}, None), ({"enabled": None}, None)])
def test_program_sees_disabled_controls_only(state, shown):
    rows = [{"element_index": 1, "role": "button", "label": "Pay", "element_token": "s:1", **state}]
    backend = SimpleNamespace(notebook=Notebook(), _last_target={"pid": 1, "window_id": 2})
    tool._remember_capture(backend, CaptureResult(mode="ax", width=9, height=9, elements=_parse_elements_from_structured(rows)))
    _, _, out = program.evaluate("emit(elements[0].enabled ?? null)", backend.notebook.elements, {})
    assert out == [shown]
