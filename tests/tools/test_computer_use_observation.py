"""Post-program snapshots are evidence, not action verdicts."""

import json

import pytest

from tools.computer_use import observation, program
from tools.computer_use.backend import CaptureResult, UIElement
from tools.computer_use.cua_backend_capture import _sorted_windows
from tools.computer_use.tool import _capture_response, _element_to_dict


class WindowList:
    def list_windows(self):
        return _sorted_windows({"structuredContent": {"windows": [
            {"pid": None, "window_id": 3},
            {"pid": 12, "window_id": 9, "app_name": "Editor", "title": "Draft", "z_index": 1},
            *({"pid": 12, "window_id": i, "title": "x" * 1000} for i in range(10, 110)),
        ]}})


def test_inventory_preserves_frontmost_order_and_exact_window_ids_with_bounded_titles():
    windows = observation.inventory(WindowList())
    assert windows[0] == {"pid": 12, "window_id": 9, "app": "Editor", "title": "Draft"}
    assert 1 < len(windows) < 100
    assert windows[1]["window_id"] == 10 and len(windows[1]["title"]) <= 160


_REPORT = {"ok": False, "error": "focus changed", "verdict": "uncertain", "output": [3],
           "attempted": 2, "completed": 1}
_TARGET = {"pid": 12, "window_id": 9}


def test_image_preserves_failure_and_capture_notes_without_dumping_ax():
    controls = [UIElement(i, "button", f"Choice {i}", (150, 0, 50, 10)) for i in range(1, 101)]
    cap = CaptureResult("ax", 100, 100, elements=controls, ax_max_elements=100)
    capture = json.loads(_capture_response(cap))
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR"}}
    meta = {"screenshot_path": "capture.png", "bounds_scale": capture["bounds_scale"], "elements": 100}
    envelope = {"_multimodal": True, "meta": meta, "text_summary": capture["summary"],
                "content": [{"type": "text", "text": capture["summary"]}, image]}
    result = observation.format_response(
        envelope, windows=observation.inventory(WindowList())[:1], target=_TARGET,
        report=_REPORT, elements=[_element_to_dict(e) for e in controls],
    )
    text = result["text_summary"]
    assert result["content"] == [{"type": "text", "text": text}, image]
    assert result["meta"] == meta and result["action_result"] == _REPORT
    assert _REPORT.items() <= json.loads(text.splitlines()[0]).items()
    assert all(note in text for note in ("Draft", "target", "capture.png", "estimated scale",
                                         "capped at 100", "partial", "Choice 1"))
    assert "Choice 39" not in text and len(text) < 2200


def test_text_fallback_preserves_fresh_controls_and_separates_capture_failure():
    capture = _capture_response(CaptureResult("ax", 640, 480, elements=[UIElement(8, "button", "Save")]))
    payload = json.loads(capture)
    result = json.loads(observation.format_response(
        capture, windows=[], target=_TARGET, report=_REPORT, elements=payload["elements"],
    ))
    assert payload.items() <= result.items() and _REPORT.items() <= result.items()
    assert result["target"] == _TARGET and result["windows"] == []
    failure = json.loads(observation.format_response(
        '{"error":"capture failed"}', windows=[], target=None, report=_REPORT, elements=payload["elements"],
        verify_pattern=("Save", "i"),
    ))
    assert failure["capture_error"] == "capture failed" and _REPORT.items() <= failure.items()
    assert failure["verification"]["error"] and failure["target"] is None


@pytest.mark.skipif(not program.available(), reason="requires quickjs-ng")
def test_verify_searches_post_action_rows_in_disposable_js_not_just_preview():
    rows = [{"index": i, "role": "button", "label": "Cancel"} for i in range(12)]
    rows.extend([{"index": 30, "role": "text", "label": "Saved", "bounds": [202, 404, 8, 10], "center": [6, 9]},
                 {"index": 32, "role": "text", "label": "Saved again"}])

    def verify(pattern, flags=""):
        result = json.loads(observation.format_response(
            '{"mode":"ax"}', windows=[], target=_TARGET, report=_REPORT, elements=rows,
            verify_pattern=(pattern, flags),
        ))
        assert _REPORT.items() <= result.items()
        return result["verification"]

    matches = verify("text saved", "gi")["matches"]
    assert matches == [[30, "text", "Saved", 6, 9], [32, "text", "Saved again", None, None]]
    rows[0]["description"] = "confirmed"
    rows[0]["value"] = "Done"
    assert verify("confirmed Done")["count"] == 1
    assert verify("^saved$", "gi")["matches"] == [matches[0]]
    assert verify("^Cancel$")["count"] == 12
    assert verify("missing")["matches"] == []
    assert verify("(")["error"]
    rows[0]["label"] = "a" * 90 + "!"
    assert verify("(a+)+$")["error"]
