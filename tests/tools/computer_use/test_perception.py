"""Local perception preserves the registry, input, approval and capture contracts."""

from __future__ import annotations

import base64
import io
import json
import subprocess
from dataclasses import replace
from unittest.mock import Mock

import pytest
from PIL import Image

from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from tests.bot_desktop_lease import reset_lease
from tests.computer_use_fakes import NoopBackend, reset_backend
from tools.computer_use import perception, tool
from tools.computer_use.backend import ActionResult, CaptureResult, UIElement
from tools.computer_use_tool import registry


def capture(elements=(), mode="som"):
    encoded = io.BytesIO()
    Image.new("RGB", (600, 400), "white").save(encoded, format="PNG")
    raw = encoded.getvalue()
    return CaptureResult(mode=mode, width=600, height=400, png_b64=base64.b64encode(raw).decode(),
                         png_bytes_len=len(raw), app="Canvas", window_title="Sample", elements=list(elements))


def controls():
    return [UIElement(7, "AXButton", "Save", element_token="s3:7"),
            UIElement(9, "AXTextField", "Filename", element_token="s3:9")]


def configure(**options):
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({"computer_use": {
        "local_perception": {"mode": "auto", **options}}}))


@pytest.fixture
def rig(monkeypatch):
    reset_backend()
    reset_lease()
    configure()
    backend = NoopBackend()
    backend._last_target = {"pid": 123, "window_id": 456}
    backend._last_app = "Canvas"
    backend.capture = Mock(side_effect=lambda **kw: replace(backend.frame, mode=kw.get("mode", "som")))
    backend.frame = capture()
    monkeypatch.setattr(tool, "_new_backend", lambda mode: backend)
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: True)
    aux = Mock(return_value=json.dumps({"vision_analysis": "Visual detail", "mode": "vision"}))
    monkeypatch.setattr(tool, "_route_capture_through_aux_vision", aux)
    backend.aux = aux
    yield backend
    reset_backend()
    reset_lease()


def dispatch(**args):
    return json.loads(registry.dispatch("computer_use", {"action": "capture", **args}, session_id="elara"))


@pytest.mark.platforms("macos")
def test_ax_bypasses_ocr_and_aux_and_explicit_vision_still_runs(rig, monkeypatch):
    rig.frame = capture(controls())
    ocr = Mock(side_effect=AssertionError("AX should not run OCR"))
    monkeypatch.setattr(perception, "_run_ocr", ocr)
    for _ in range(3):
        result = dispatch()
        assert result["perception"]["tier"] == "ax"
        assert [e["index"] for e in result["elements"]] == [7, 9]
        assert result["screenshot_path"]
        assert "vision_analysis" not in result
    assert rig.frame.elements[0].element_token == "s3:7"
    rig.aux.assert_not_called()
    ocr.assert_not_called()
    assert dispatch(mode="vision")["vision_analysis"] == "Visual detail"
    rig.aux.assert_called_once()


@pytest.mark.platforms("macos")
def test_ocr_observations_do_not_become_driver_indices(rig, monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    row = {"text": "Canvas item", "bounds": [100, 80, 90, 20], "center": [145, 90],
           "confidence": 0.99, "coordinate_space": "screenshot_pixels"}
    monkeypatch.setattr(perception, "_run_ocr", lambda *a: ((row,), 0))
    result = dispatch()
    assert result["elements"] == []
    assert result["ocr"] == [row]
    assert result["perception"]["needs_vision"] is False
    rig.aux.assert_not_called()
    tool.set_approval_callback(lambda *a, **kw: "once")
    action = dispatch(action="click", coordinate=result["ocr"][0]["center"])
    assert action["verdict"]["decision"] == "verify_fresh_state"
    assert rig.calls[-1] == ("click", {"element": None, "x": 145, "y": 90, "button": "left",
                                       "click_count": 1, "modifiers": None,
                                       "delivery_mode": None, "bring_to_front": False})


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("failure,status", [(subprocess.TimeoutExpired("ocr", 1.5), "timeout"),
                                            (FileNotFoundError(), "unavailable"),
                                            (ValueError("protocol"), "error")])
def test_local_failure_has_no_hidden_remote_latency(rig, monkeypatch, failure, status):
    monkeypatch.setattr(perception, "_run_ocr", Mock(side_effect=failure))
    result = dispatch()
    assert result["perception"]["status"] == status
    assert result["perception"]["needs_vision"] is True
    assert "mode='vision'" in result["summary"]
    rig.aux.assert_not_called()


@pytest.mark.platforms("macos")
def test_automatic_vision_fallback_is_opt_in(rig, monkeypatch):
    configure(vision_fallback="auto")
    monkeypatch.setattr(perception, "_run_ocr", lambda *a: ((), 0))
    assert dispatch()["vision_analysis"] == "Visual detail"
    assert "Local OCR empty" in rig.aux.call_args.args[1]


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("options", [{"mode": "ocr"}, {"ocr_apps": ["canvas"]}])
def test_partially_accessible_app_can_prefer_ocr(rig, monkeypatch, options):
    configure(**options)
    rig.frame = capture(controls())
    ocr = Mock(return_value=((), 0))
    monkeypatch.setattr(perception, "_run_ocr", ocr)
    assert dispatch()["perception"]["tier"] == "ocr"
    ocr.assert_called_once()


@pytest.mark.platforms("macos")
def test_capture_after_preserves_verdict_and_exact_target(rig, monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    rig.frame = capture(controls())
    tool.set_approval_callback(lambda *a, **kw: "once")
    rig.click = Mock(return_value=ActionResult(ok=True, action="click", effect="unverifiable",
                                              path="ax", escalation={"recommended": "foreground"}))
    result = dispatch(action="click", element=7, capture_after=True)
    assert result["verdict"]["decision"] == "verify_fresh_state"
    assert result["effect"] == "unverifiable" and result["path"] == "ax"
    assert result["perception"]["tier"] == "ax"
    rig.capture.assert_called_once_with(mode="som", pid=123, window_id=456)
    rig.aux.assert_not_called()


@pytest.mark.platforms("macos")
def test_ocr_does_not_bypass_denied_input(rig, monkeypatch):
    from approval import gate

    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    tool.set_approval_callback(lambda *a, **kw: "deny")
    result = dispatch(action="click", coordinate=[145, 90])
    assert "error" in result
    assert rig.calls == []
    rig.capture.assert_not_called()


@pytest.mark.platforms("macos")
def test_takeover_prevents_even_local_ocr(rig, monkeypatch):
    from bots.desktop import lease

    def crossed(**kw):
        lease.acquire("human")
        lease.release("human")
        return rig.frame

    rig.capture.side_effect = crossed
    ocr = Mock(side_effect=AssertionError("human's capture reached OCR"))
    monkeypatch.setattr(perception, "_run_ocr", ocr)
    assert dispatch()["code"] == "human_has_control"
    ocr.assert_not_called()
    rig.aux.assert_not_called()


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("fallback", ["explicit", "auto"])
def test_takeover_during_ocr_prevents_reply_and_aux_fallback(rig, monkeypatch, fallback):
    from bots.desktop import lease

    configure(vision_fallback=fallback)

    def crossed(*args):
        lease.acquire("human")
        lease.release("human")
        return (), 0

    monkeypatch.setattr(perception, "_run_ocr", crossed)
    assert dispatch()["code"] == "human_has_control"
    rig.aux.assert_not_called()
    assert tool._last_screenshot_state == {}


@pytest.mark.parametrize("mode,native", [("ax", False), ("vision", False), ("som", True)])
def test_explicit_modes_and_native_models_do_not_run_local_perception(rig, monkeypatch, mode, native):
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: not native)
    ocr = Mock(side_effect=AssertionError("unexpected local OCR"))
    monkeypatch.setattr(perception, "_run_ocr", ocr)
    result = registry.dispatch("computer_use", {"action": "capture", "mode": mode})
    if native:
        assert result["_multimodal"] is True
    elif mode == "ax":
        assert "vision_analysis" not in json.loads(result)
    else:
        assert json.loads(result)["vision_analysis"] == "Visual detail"
    ocr.assert_not_called()


def test_default_config_is_legacy_and_profile_paths_are_resolved_per_call(tmp_path):
    assert perception.PerceptionConfig.parse({}).mode == perception.PerceptionMode.OFF
    paths = []
    for name in ["first", "second"]:
        home = tmp_path / name
        token = set_hermes_home_override(home)
        try:
            paths.append(perception.PerceptionConfig.parse({"local_perception": {"mode": "auto"}}).ocr_binary)
        finally:
            reset_hermes_home_override(token)
    assert paths == [str(tmp_path / n / "bin" / "elara-ocr") for n in ["first", "second"]]


def test_chrome_only_is_not_useful_ax():
    assert not perception.useful_ax([UIElement(1, "AXWindow", "Canvas"), UIElement(2, "AXButton", "Close"),
                                     UIElement(3, "AXGroup", "Items")])
    assert perception.useful_ax(controls())


def test_ocr_geometry_is_image_local_and_bounded():
    data = {"version": 1, "width": 600, "height": 400, "lines": [
        {"text": "Open", "bounds": [599.2, 399.1, 0.8, 0.9], "confidence": 0.9}]}
    rows, truncated = perception._parse_ocr(json.dumps(data), 600, 400)
    assert rows[0]["center"] == [599, 399]
    assert truncated == 0
    with pytest.raises(ValueError, match="dimensions"):
        perception._parse_ocr(json.dumps(data), 1200, 800)
    data["lines"][0]["bounds"] = [-500, 0, 20, 20]
    with pytest.raises(ValueError, match="outside"):
        perception._parse_ocr(json.dumps(data), 600, 400)


def test_ocr_budgets_preserve_geometry_and_report_truncation():
    data = {"version": 1, "width": 600, "height": 400, "lines": [
        {"text": "x" * 600, "bounds": [10, 10, 20, 20], "confidence": 0.9}] * 103}
    rows, truncated = perception._parse_ocr(json.dumps(data), 600, 400)
    assert len(rows) == 100 and truncated == 3
    assert rows[0]["text_truncated"] and len(rows[0]["text"]) == 500
