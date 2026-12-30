"""A notebook row's `center` must be a point the model can click: on the control and inside the window."""
from types import SimpleNamespace

import pytest

from tools.computer_use import native_ax, tool
from tools.computer_use.backend import CaptureResult
from tools.computer_use.cua_backend_parse import _parse_elements_from_structured
from tools.computer_use.notebook import Notebook


def _row(index, x, y, w, h, parent=None):
    rect = {"x": x, "y": y, "w": w, "h": h}
    return {"element_index": index, "role": "button", "label": f"c{index}", "element_token": f"s:{index}",
            "frame": rect, "screenshot_frame": rect, **({} if parent is None else {"parent_index": parent})}


def _centers(cap):
    backend = SimpleNamespace(notebook=Notebook(), _last_target={"pid": 1, "window_id": 2})
    tool._remember_capture(backend, cap)
    return {e["index"]: e.get("center") for e in backend.notebook.elements}


@pytest.mark.parametrize("labelled_read", [False, True])
def test_offscreen_centers_are_omitted(labelled_read):
    rows = [_row(1, 0, 0, 200, 100), _row(2, 180, 10, 100, 20), _row(3, -90, 40, 100, 20), _row(4, 20, 160, 50, 20),
            _row(5, 150, 0, 100, 50, 1), _row(6, 190, 40, 80, 40, 5)]  # 6 is also cut by its pane, 5
    if labelled_read:
        sc = {"pid": 1, "window_id": 2, "snapshot_id": "s", "truncated": False, "elements_complete": True,
              "elements": rows, "total_element_count": len(rows), "returned_element_count": len(rows),
              "screenshot_width": 200, "screenshot_height": 100}
        cap = native_ax.parse_read(sc, {"pid": 1, "window_id": 2}).capture
    else:
        cap = CaptureResult(mode="som", width=200, height=100, elements=_parse_elements_from_structured(rows))
    assert _centers(cap) == {1: [100, 50], 2: None, 3: None, 4: None, 5: None, 6: None}


def test_offscreen_center_is_not_moved_onto_a_sticky_footer():
    # Edit address sits behind Place order. Clamping its midpoint to the viewport hits Place order.
    rows = [_row(1, 320, 588, 160, 40), _row(2, 290, 550, 220, 50)]
    cap = CaptureResult(mode="som", width=800, height=600, elements=_parse_elements_from_structured(rows))
    assert _centers(cap) == {1: None, 2: [400, 575]}


def test_center_stays_put_when_it_was_already_inside_the_window():
    # A menu item drawn outside its parent, and a read with no screenshot size.
    rows = [_row(1, 10, 10, 40, 10), _row(2, 10, 30, 41, 11, 1)]
    elements = _parse_elements_from_structured(rows)
    assert _centers(CaptureResult(mode="som", width=200, height=100, elements=elements))[2] == [30, 36]
    assert _centers(CaptureResult(mode="ax", width=0, height=0, elements=elements))[2] == [30, 36]
