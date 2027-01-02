"""A missing capture_after observation must not invite replay of delivered input."""
import json
from unittest.mock import Mock

import pytest

from tools.computer_use import tool
from tools.computer_use.backend import ActionResult, CaptureResult, UIElement


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(tool, "_capture_after_mode", lambda: "som")
    monkeypatch.setattr(tool, "_persist_capture_image", lambda cap: None)
    b = Mock(_last_app="Notes", _last_target={"pid": 11, "window_id": 22}, notebook=None)
    b.click.return_value = ActionResult(True, "click", effect="confirmed")
    return b


def follow(backend, batch=False, mode="som"):
    step = {"action": "click", "element": 1}
    args = {"action": "run_steps", "steps": [step]} if batch else step
    result = json.loads(tool._dispatch(backend, "run_steps" if batch else "click", {**args, "capture_after": True}, session_id="follow"))
    backend.click.assert_called_once()
    backend.capture.assert_called_once_with(mode=mode, pid=11, window_id=22)
    return result


@pytest.mark.parametrize("case, missing", [
    ("ax", True), ("ax_hidden_pixels", True), ("rows", False), ("aux_empty", True),
    ("aux_rows", False), ("unchanged", False), ("analysis", False),
])
def test_observation_depends_on_visible_evidence(backend, monkeypatch, case, missing):
    mode = "ax" if case.startswith("ax") else "som"
    monkeypatch.setattr(tool, "_capture_after_mode", lambda: mode)
    rows = [UIElement(1, "AXButton", "Send")] if case.endswith("rows") else []
    pixels = None if case in ("ax", "rows") else "aW1hZ2U="
    backend.capture.return_value = CaptureResult(mode, 320, 240, png_b64=pixels, elements=rows, window_title="Canvas")
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: True)
    analysis = json.dumps({"elements": [], "vision_analysis": "Canvas"}) if case == "analysis" else None
    monkeypatch.setattr(tool, "_route_capture_through_aux_vision", lambda *a, **kw: analysis)
    monkeypatch.setattr(tool, "_screenshot_dedup_check", lambda *a: case == "unchanged")
    result = follow(backend, mode=mode)
    assert result["ok"] and result["verdict"] == {"decision": "done"}
    assert ("observation_error" in result) == missing
    if mode == "ax":
        assert "AX" in result["observation_error"] and "closed" not in result["hint"]
        assert "vision" in result["hint"] and result["window_title"] == "Canvas"
    if case.startswith("aux"):
        assert result["vision_unavailable"] and ("drive via" in result["summary"]) == bool(rows)
    if case == "unchanged":
        assert result["screen_unchanged"]
    if case == "analysis":
        assert result["vision_analysis"] == "Canvas"
    if rows:
        assert result["elements"][0]["label"] == "Send"


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_missing_followup_gates_escalation_without_losing_outcome(backend, batch, raises):
    backend.click.return_value = ActionResult(True, "click", effect="suspected_noop", escalation={"recommended": "px"})
    if raises:
        backend.capture.side_effect = RuntimeError("private details")
    else:
        backend.capture.return_value = CaptureResult("som", 0, 0)
    result = follow(backend, batch)
    assert "private details" not in str(result) and "re-issue" not in str(result)
    assert result["observation_error"] and "do not repeat" in result["hint"]
    assert result["verdict"] == {"decision": "escalate", "recommended": "px", "hint": result["hint"]}
    if batch:
        assert not result["ok"] and result["completed"] == 0 and result["failed_step"] == 1
    receipt = result["steps"][0] if batch else result
    assert receipt["ok"] and receipt["effect"] == "suspected_noop"


@pytest.mark.parametrize("batch", [False, True])
def test_missing_followup_keeps_advice_for_typing_that_landed_nothing(backend, batch):
    backend.type_text.return_value = ActionResult(
        True, "type", code="type_text_incomplete", meta={"delivered_chars": 0, "requested_chars": 3})
    backend.capture.side_effect = RuntimeError("window closed")
    step = {"action": "type", "text": "abc"}
    args = {"action": "run_steps", "steps": [step]} if batch else step
    result = json.loads(tool._dispatch(backend, args["action"], {**args, "capture_after": True}))
    backend.type_text.assert_called_once()
    assert result["observation_error"] and "set_value" in result["hint"]
    assert result["verdict"]["recommended"] == "set_value" and "0 characters landed" in result["verdict"]["hint"]


def test_failed_aux_frame_is_not_evidence_for_next_click(backend, monkeypatch):
    monkeypatch.setattr(tool, "_last_screenshot_state", {})
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: True)
    route = Mock(return_value=None)
    monkeypatch.setattr(tool, "_route_capture_through_aux_vision", route)
    frame = CaptureResult("som", 320, 240, png_b64="aW1hZ2U=", window_title="Canvas")
    backend.capture.return_value = frame
    backend.click.return_value = ActionResult(True, "click", effect="suspected_noop", escalation={"recommended": "px"})
    assert json.loads(tool._capture_response(frame, session_id="follow"))["vision_unavailable"]
    result = follow(backend)
    assert result["observation_error"] and not result.get("screen_unchanged")
    assert "re-issue" not in result["verdict"]["hint"]
    assert route.call_count == 2


def test_anchored_program_click_is_delivered(backend, monkeypatch):
    """A window already seen anchors the program; its first click must still reach the driver."""
    monkeypatch.setattr(tool, "_capture_after_mode", lambda: "ax")
    monkeypatch.setattr(tool, "_request_approval", lambda *a, **kw: None)
    book = backend.notebook = tool.Notebook()
    book.scope("follow", 1)
    backend._clear_active_target.side_effect = book.invalidate
    backend.sequence_blocked.return_value = None
    backend.list_windows.return_value = [{**backend._last_target, "app": "Notes", "title": "Draft"}]
    backend.capture.return_value = CaptureResult(
        "ax", 320, 240, app="Notes", window_title="Draft", elements=[UIElement(1, "AXButton", "Save")])
    shot = tool._observe(backend, {}, None, lambda: None, "follow", {"action": "program", "ok": True, "completed": 0})
    assert tool.lookup(book.windows, book.target), shot
    reply = json.loads(tool._execute_plan(
        backend, {"capture_after": False}, book.target, [{"action": "click", "element": 1}], {}, [],
        lambda: None, "follow"))
    backend.click.assert_called_once()
    assert reply["ok"] and reply["completed"] == 1
