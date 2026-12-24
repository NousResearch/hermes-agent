"""Negotiate Cua 0.35's structured window view (Refs #47072, Surface 2)."""
import json
import sys
from pathlib import Path

import pytest

from tools.computer_use import cua_backend, cua_backend_session
from tools.computer_use.native_ax import parse_read
from tools.computer_use.observation import resolve_press


_FORMAT = {"type": "string", "enum": ["markdown", "elements", "both"]}
_WINDOW = {"element_index": 0, "role": "AXWindow", "label": "Fixture",
           "element_token": "s1234abcd:0", "frame": {"x": 0, "y": 0, "w": 800, "h": 600}}
_BUTTON = {"element_index": 7, "role": "AXButton", "label": "Increment",
           "element_token": "s1234abcd:7", "frame": {"x": 10, "y": 20, "w": 30, "h": 40}}
_LEGACY = {"pid": 101, "window_id": 202, "session": "test-session", "max_elements": 200}


def _backend(monkeypatch):
    backend = cua_backend.CuaDriverBackend()
    backend._active_pid, backend._active_window_id = 101, 202
    backend._session_id = "test-session"
    backend._session._tool_schemas = {"get_window_state": {"properties": {"tree_format": _FORMAT}}}
    backend._session._capabilities = {"get_window_state": set()}
    monkeypatch.setattr(cua_backend, "_cua_configured_ax_max_elements", lambda: 200)
    return backend


def _elements_result():
    # Cua 0.35.3 window_state_view::apply removes tree_markdown AND the text tree in elements mode.
    return {"data": 'window_id=202 pid=101 elements=2 snapshot_id=s1234abcd\n\n'
                    '(tree is in structuredContent.elements; pass tree_format "markdown" for the compact text rendering)',
            "structuredContent": {"tree_format": "elements", "snapshot_id": "s1234abcd",
                                  "elements": [_WINDOW, _BUTTON]}, "images": ["cG5n"]}


def test_vision_requests_pixels_when_window_state_defaults_to_ax(monkeypatch):
    backend = _backend(monkeypatch)
    props = backend._session._tool_schemas["get_window_state"]["properties"]
    props["include_screenshot"] = {"type": "boolean", "default": False}

    def window_state(name, args):
        assert name == "get_window_state"
        assert (args["pid"], args["window_id"]) == (101, 202)
        return {"images": ["cG5n"] if args.get("include_screenshot") else []}

    monkeypatch.setattr(backend._session, "call_tool", window_state)
    monkeypatch.setattr(backend, "_cli_refetch", lambda *args: None)
    cap = backend.capture("vision", pid=101, window_id=202)
    assert cap.png_b64 == "cG5n"
    assert not cap.elements


def test_tree_only_som_suggests_vision_without_automatic_recapture(monkeypatch):
    backend = _backend(monkeypatch)
    backend._session._capabilities["screenshot"] = set()
    response = {**_elements_result(), "images": []}

    def window_state(name, args):
        assert name == "get_window_state"
        return response

    monkeypatch.setattr(backend._session, "call_tool", window_state)
    cap = backend.capture("som", pid=101, window_id=202)
    assert cap.elements and not cap.png_b64 and "vision" in cap.note
    assert not backend.capture("ax", pid=101, window_id=202).note


@pytest.mark.parametrize(("schema", "supported"), [
    (None, False),
    ({}, False),
    ({"properties": []}, False),
    ({"properties": {"tree_format": _FORMAT}}, True),
    ({"properties": {"tree_format": {"type": "string"}}}, True),
    ({"properties": {"tree_format": {"enum": ["markdown", "both"]}}}, False),
    ({"properties": {"tree_format": {"type": "integer"}}}, False),
    ({"properties": {"tree_format": {"enum": "elements"}}}, False),
    ({"properties": {"tree_format": None}}, False),
    ({"properties": {"tree_format": {"$ref": "https://invalid.example/schema"}}}, False),
])
def test_window_args_negotiate_only_an_accepted_value(monkeypatch, schema, supported):
    backend = _backend(monkeypatch)
    remote_reads = []
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: remote_reads.append(args))
    backend._session._tool_schemas = {"get_window_state": schema}
    expected = dict(_LEGACY)
    if supported:
        expected["tree_format"] = "elements"
    # In particular, old/malformed/rejecting schemas keep the serialized legacy payload unchanged.
    assert json.dumps(backend._gws_args()) == json.dumps(expected)
    assert remote_reads == []


@pytest.mark.parametrize(("mode", "metadata"), [("ax", {"window_title": "WindowServer title"}), ("som", {})])
def test_elements_only_capture_keeps_title_frames_and_driver_tokens(monkeypatch, mode, metadata):
    backend = _backend(monkeypatch)
    response = _elements_result()
    response["structuredContent"].update(metadata)
    monkeypatch.setattr(backend._session, "call_tool", lambda name, args: response)
    cap = backend.capture(mode, pid=101, window_id=202)
    assert cap.window_title == metadata.get("window_title", _WINDOW["label"])
    assert [(e.index, e.bounds, e.element_token) for e in cap.elements] == [
        (0, (0, 0, 800, 600), _WINDOW["element_token"]),
        (7, (10, 20, 30, 40), _BUTTON["element_token"])]
    assert backend._snapshot_tokens == {0: _WINDOW["element_token"], 7: _BUTTON["element_token"]}
    assert cap.png_b64 == response["images"][0]


@pytest.mark.parametrize("mode", ["ax", "som", "vision"])
@pytest.mark.platforms("windows", "posix")
@pytest.mark.parametrize("maximum", [None, 2000, 4000])
def test_mcp_and_cli_refetch_choose_the_same_view(monkeypatch, mode, maximum):
    backend = _backend(monkeypatch)
    if maximum is not None:
        props = backend._session._tool_schemas["get_window_state"]["properties"]
        props["timeout_ms"] = {"type": "integer", "maximum": maximum}
    backend._session._embedded_daemon = None
    requests, shot_files = [], []
    # An elements-mode reply may retain the driver's explanatory text even when the payload is lost.
    partial = _elements_result() if mode != "vision" else {}
    partial.pop("structuredContent", None)
    partial.pop("images", None)
    monkeypatch.setattr(backend._session, "call_tool", lambda name, args: requests.append(dict(args)) or partial)
    monkeypatch.setattr("tools.computer_use.cua_backend_driver.resolve_cua_driver_cmd", lambda: "unused-driver")

    def cli_json(cmd, env, name, timeout):
        assert cmd[:3] == ["unused-driver", "call", "get_window_state"]
        args = json.loads(cmd[3])
        shot = Path(args.pop("screenshot_out_file"))
        assert shot.is_file()
        shot_files.append(shot)
        requests.append(args)
        return {**_elements_result()["structuredContent"], "screenshot_png_b64": "cG5n"}

    monkeypatch.setattr(cua_backend_session, "_cli_run_json", cli_json)
    cap = backend.capture(mode, pid=101, window_id=202)
    expected = dict(_LEGACY)
    if mode != "vision":
        expected["tree_format"] = "elements"
        if sys.platform == "win32" and maximum == 4000:
            expected["timeout_ms"] = 4000
        assert cap.elements[1].element_token == _BUTTON["element_token"]
    else:
        assert cap.elements == [] and backend._snapshot_tokens == {}
    assert requests == [expected, expected]
    assert cap.png_b64 == "cG5n"
    assert all(not shot.exists() for shot in shot_files)


@pytest.mark.platforms("windows")
def test_windows_sequence_checks_live_owner_and_foreground_before_dispatch():
    import os

    import win32gui

    # A hidden, enabled window belongs to this process but cannot own foreground input.
    hwnd = win32gui.CreateWindow("STATIC", "Hermes sequence test", 0, 0, 0, 100, 50, 0, 0, 0, None)
    target = {"pid": os.getpid(), "window_id": hwnd}
    backend = cua_backend.CuaDriverBackend()
    try:
        assert not backend.sequence_blocked(target, foreground=False)
        assert backend.sequence_blocked(target, foreground=True)
        assert backend.sequence_blocked({**target, "pid": os.getpid() + 1}, foreground=False)
        win32gui.EnableWindow(hwnd, False)
        assert backend.sequence_blocked(target, foreground=False)
    finally:
        win32gui.DestroyWindow(hwnd)
    assert backend.sequence_blocked(target, foreground=False)


@pytest.mark.platforms("posix", "windows")
def test_only_mac_full_untruncated_snapshot_can_substitute_counts_for_completion():
    target = {"pid": 101, "window_id": 202}
    data = dict(_elements_result()["structuredContent"], **target, truncated=False, elements_complete=False,
                element_count=2, total_element_count=2, returned_element_count=2)
    if sys.platform == "darwin":
        assert len(parse_read(data, target).capture.elements) == 2
    else:
        with pytest.raises(ValueError):
            parse_read(data, target)
    for delta in ({"truncated": True}, {"returned_element_count": 1}, {"total_element_count": 3},
                  {"filtered_element_count": 2}, {"snapshot_id": "stale"}):
        with pytest.raises(ValueError):
            parse_read({**data, **delta}, target)
    with pytest.raises(ValueError):
        parse_read(data, {**target, "query": "Increment"})


def test_press_requires_complete_projection_and_one_fresh_exact_match():
    target = {"pid": 101, "window_id": 202}
    data = dict(_elements_result()["structuredContent"], **target, truncated=False, elements_complete=True,
                element_count=2, total_element_count=2, returned_element_count=2)
    assert resolve_press(parse_read(data, target).capture, "Increment", None) == (7, 1)
    for change in ({"truncated": True}, {"total_element_count": 307}, {"pid": 102}, {"snapshot_id": "other"}):
        with pytest.raises(ValueError):
            parse_read({**data, **change}, target)
    second = dict(_BUTTON, element_index=301, element_token="s1234abcd:301")
    query = dict(data, total_element_count=307, elements=[_BUTTON, second])
    cap = parse_read(query, {**target, "query": "Increment"}).capture
    assert resolve_press(cap, "Increment", None) == (None, 2)


def test_vision_ignores_elements_without_cli_refetch(monkeypatch):
    backend = _backend(monkeypatch)
    requests = []
    monkeypatch.setattr(backend._session, "call_tool", lambda name, args: requests.append(dict(args)) or _elements_result())
    cap = backend.capture("vision", pid=101, window_id=202)
    assert requests == [_LEGACY]
    assert cap.png_b64 == "cG5n" and cap.elements == [] and backend._snapshot_tokens == {}


_WAIT_STEP = {"properties": {"steps": {"items": {"properties": {"wait_for": {"type": "object"}}}},
                             **{k: {} for k in ("pid", "window_id", "session")}}}
_STEP_OK = {"tool": "wait_for", "ok": True}


def test_event_wait_checks_the_complete_step_and_negotiated_support():
    session = cua_backend.CuaDriverBackend()._session
    args = {"pid": 101, "window_id": 202, "session": "session",
            "steps": [{"wait_for": {"name": "Ready", "timeout_ms": 1500}}]}
    session._tool_schemas["run_steps"] = _WAIT_STEP
    assert not session.supports_event_wait(args)
    session.event_waits = True
    assert session.supports_event_wait(args)
    for props in (3, "wait_for", [], {}, {"wait_for": {"type": "string"}}):
        session._tool_schemas["run_steps"] = {"properties": {
            **_WAIT_STEP["properties"], "steps": {"items": {"properties": props}}}}
        assert not session.supports_event_wait(args)


def test_only_an_explicit_refusal_can_retry_and_all_success_flags_are_required():
    from tools.computer_use.cua_backend_capture import _wait_receipt

    for code in ("transport_outcome_unknown", "timeout_outcome_unknown"):
        envelope = cua_backend_session._outcome_unknown("run_steps", TimeoutError(), code)
        with pytest.raises(RuntimeError) as exc:
            _wait_receipt(envelope)
        assert str(exc.value) == envelope["data"]
    assert _wait_receipt({"isError": True, "structuredContent": {"code": "not_allowed"}}) is None
    success = {"ok": True, "steps": [_STEP_OK]}
    assert _wait_receipt({"isError": False, "structuredContent": success}) is True
    assert _wait_receipt({"isError": True, "structuredContent": success}) is False
    for result in ({}, {**success, "ok": False}, {"ok": True, "steps": []},
                   {"ok": True, "steps": [_STEP_OK, _STEP_OK]},
                   {"ok": True, "steps": [{**_STEP_OK, "ok": False}]},
                   {"ok": True, "steps": [{**_STEP_OK, "tool": "click"}]}):
        assert _wait_receipt({"isError": False, "structuredContent": result}) is False
