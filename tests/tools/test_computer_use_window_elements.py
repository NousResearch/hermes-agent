"""Negotiate Cua 0.35's structured window view (Refs #47072, Surface 2)."""
import asyncio
import json
import logging
from concurrent.futures import Future
from pathlib import Path
from threading import Event
from time import perf_counter

import pytest

from tools.computer_use import cua_backend, cua_backend_session
from tools.computer_use.tool import _dispatch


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
def test_mcp_and_cli_refetch_choose_the_same_view(monkeypatch, mode):
    backend = _backend(monkeypatch)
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
        assert cap.elements[1].element_token == _BUTTON["element_token"]
    else:
        assert cap.elements == [] and backend._snapshot_tokens == {}
    assert requests == [expected, expected]
    assert cap.png_b64 == "cG5n"
    assert all(not shot.exists() for shot in shot_files)


def test_vision_ignores_elements_without_cli_refetch(monkeypatch):
    backend = _backend(monkeypatch)
    requests = []
    monkeypatch.setattr(backend._session, "call_tool", lambda name, args: requests.append(dict(args)) or _elements_result())
    cap = backend.capture("vision", pid=101, window_id=202)
    assert requests == [_LEGACY]
    assert cap.png_b64 == "cG5n" and cap.elements == [] and backend._snapshot_tokens == {}


@pytest.fixture
def window_driver(monkeypatch):
    backend = _backend(monkeypatch)
    session = backend._session
    window = {"app_name": "Demo", "pid": 101, "window_id": 202, "title": "First conversation",
              "bounds": {"x": 0, "y": 0, "width": 800, "height": 600}}
    calls = []

    async def call_tool(name, args):
        calls.append((name, dict(args)))
        if name == "get_window_state":
            capture = _elements_result()
            capture["structuredContent"].update(window_title=window["title"], window_bounds=dict(window["bounds"]))
            return capture
        if name == "list_windows":
            return {"structuredContent": {"windows": [window]}, "isError": False}
        return {"data": "delivered", "isError": False}

    def unexpected_recovery(*args, **kwargs):
        pytest.fail("scripted window driver attempted transport recovery")

    monkeypatch.setattr(session, "_call_tool_async", call_tool)
    monkeypatch.setattr(session, "_call_tool_via_cli", unexpected_recovery)
    monkeypatch.setattr(session, "_recreate_session", unexpected_recovery)
    session._capabilities["scroll"] = {"input.scroll.coordinates"}
    session._capabilities["bring_to_front"] = set()
    session._tool_schemas["list_windows"] = {"properties": {"pid": {"type": "integer"}}}
    session._tool_schemas["click"] = {"properties": {"delivery_mode": {"type": "string"}}}
    session._declared_session_id = backend._session_id
    session._started = True
    session._bridge.start()
    try:
        yield backend, window, calls
    finally:
        session._bridge.stop()


@pytest.mark.parametrize(("action", "args", "scroll_coordinates"), [
    ("click", {"coordinate": [12, 25]}, True),
    ("double_click", {"coordinate": [12, 25]}, True),
    ("right_click", {"coordinate": [12, 25]}, True),
    ("drag", {"from_coordinate": [12, 25], "to_coordinate": [33, 50]}, True),
    ("scroll", {"coordinate": [12, 25]}, True),
    pytest.param("scroll", {"coordinate": [12, 25]}, False, id="scroll-without-point-support"),
    pytest.param("click", {"coordinate": [12, 25], "delivery_mode": "foreground", "bring_to_front": True}, True,
                 id="click-with-foreground-focus"),
])
def test_coordinate_input_refuses_changed_window(window_driver, action, args, scroll_coordinates):
    backend, window, calls = window_driver
    if not scroll_coordinates:
        backend._session._capabilities["scroll"].clear()
    capture = backend.capture(pid=101, window_id=202)
    assert capture.window_title == "First conversation"
    window["title"] = "Second conversation"
    calls.clear()

    result = json.loads(_dispatch(backend, action, args))

    assert result["ok"] is False
    assert result["code"] == "stale_coordinate"
    assert result["message"] == "window changed since the capture these coordinates came from; capture again"
    assert "Second conversation" not in result["message"]
    assert result["verdict"]["decision"] == "verify_fresh_state"
    assert calls == [("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"})]


@pytest.mark.parametrize("mode", ["som", "vision", None])
def test_repeated_coordinate_clicks_reach_unchanged_window(window_driver, mode):
    backend, _, calls = window_driver
    if mode is not None:
        backend.capture(mode=mode, pid=101, window_id=202)
    calls.clear()

    for _ in range(2):
        result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
        assert result["ok"] is True

    clicks = [args for name, args in calls if name == "click"]
    assert [(args["pid"], args["window_id"], args["x"], args["y"]) for args in clicks] == [(101, 202, 12, 25)] * 2
    assert [name for name, _ in calls] == (["list_windows", "click"] if mode is not None else ["click"]) * 2


def test_vision_capture_refuses_changed_window(window_driver):
    backend, window, calls = window_driver
    backend.capture(mode="vision", pid=101, window_id=202)
    window["title"] = "Second conversation"
    calls.clear()

    result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))

    assert result["ok"] is False
    assert result["code"] == "stale_coordinate"
    assert calls == [("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"})]


def test_vision_capture_refuses_resized_window(window_driver):
    backend, window, calls = window_driver
    backend.capture(mode="vision", pid=101, window_id=202)
    window["bounds"]["width"] = 900
    calls.clear()

    result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))

    assert result["ok"] is False
    assert result["code"] == "stale_coordinate"
    assert "size 800x600 -> 900x600" in result["message"]
    assert calls == [("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"})]


def test_exact_window_capture_uses_extracted_title_for_freshness(window_driver, monkeypatch):
    backend, window, calls = window_driver
    window["title"] = ""
    window["bounds"] = {"x": 0, "y": 0, "width": 0, "height": 0}
    orig_call = backend._session.call_tool

    def call_no_structured_title(name, args, **kwargs):
        if name == "get_window_state":
            calls.append((name, dict(args)))
            res = _elements_result()
            res["structuredContent"]["elements"] = [{**_WINDOW, "label": "Exact Conversation"}, _BUTTON]
            return res
        return orig_call(name, args, **kwargs)

    monkeypatch.setattr(backend._session, "call_tool", call_no_structured_title)
    cap = backend.capture(pid=101, window_id=202)
    assert cap.window_title == "Exact Conversation"
    calls.clear()

    # Empty title in list_windows must not false-positive when enumeration lacks window titles.
    unchanged = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert unchanged["ok"] is True
    assert [name for name, _ in calls] == ["list_windows", "click"]

    window["title"] = "Different Conversation"
    calls.clear()

    result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))

    assert result["ok"] is False
    assert result["code"] == "stale_coordinate"
    assert calls == [("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"})]


def test_preflight_takeover_fence_blocks_input_and_focus(window_driver, monkeypatch):
    backend, _, calls = window_driver
    backend.capture(pid=101, window_id=202)
    calls.clear()
    driver_call = backend._session._call_tool_async
    took_over = False

    async def lookup_then_flip(name, args):
        nonlocal took_over
        res = await driver_call(name, args)
        if name == "list_windows":
            took_over = True
        return res

    monkeypatch.setattr(backend._session, "_call_tool_async", lookup_then_flip)
    backend._session._capabilities["click"] = {"delivery_mode"}

    def _fence():
        if took_over:
            raise RuntimeError("human took over desktop")

    with pytest.raises(RuntimeError, match="human took over desktop"):
        _dispatch(backend, "click", {"coordinate": [12, 25], "delivery_mode": "foreground", "bring_to_front": True},
                  fence=_fence)
    assert calls == [("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"})]


def test_resized_window_needs_a_fresh_capture(window_driver):
    backend, window, calls = window_driver
    backend.capture(pid=101, window_id=202)
    window["bounds"]["width"] = 900
    calls.clear()

    args = {"coordinate": [12, 25]}
    result = json.loads(_dispatch(backend, "click", args))

    assert result["ok"] is False
    assert "size 800x600 -> 900x600" in result["message"] and "capture again" in result["message"]
    assert [name for name, _ in calls] == ["list_windows"]

    backend.capture(pid=101, window_id=202)
    assert json.loads(_dispatch(backend, "click", args))["ok"] is True
    assert calls[-1][0] == "click"


def test_coordinate_preflight_timeout_keeps_session_healthy(window_driver, monkeypatch, caplog):
    backend, _, calls = window_driver
    session = backend._session
    backend.capture(pid=101, window_id=202)
    calls.clear()
    driver_call = session._call_tool_async
    bridge_run = session._bridge.run
    deadlines = []
    pending = Future()
    finished = Event()

    async def stalled_window_lookup(name, args):
        if name != "list_windows":
            return await driver_call(name, args)
        calls.append((name, dict(args)))
        try:
            return await asyncio.wrap_future(pending)
        finally:
            finished.set()

    def record_deadline(coro, *, timeout, **kwargs):
        deadlines.append(timeout)
        # Exercise a real deadline without waiting 30 seconds on the unfixed code.
        if len(deadlines) == 1:
            timeout = min(timeout, 2.0)
        return bridge_run(coro, timeout=timeout, **kwargs)

    monkeypatch.setattr(session, "_call_tool_async", stalled_window_lookup)
    monkeypatch.setattr(session._bridge, "run", record_deadline)
    try:
        with caplog.at_level(logging.DEBUG, logger=cua_backend.logger.name):
            start = perf_counter()
            result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
            elapsed = perf_counter() - start
        assert result["ok"] is True
        assert elapsed < 4.0
        assert deadlines == [1.0, 30.0]
        assert calls == [
            ("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"}),
            ("click", {"pid": 101, "window_id": 202, "button": "left", "x": 12, "y": 25, "session": "test-session"}),
        ]
        assert session._timeout_suspect is False
        assert finished.wait(timeout=2.0)
        assert any(record.levelno == logging.DEBUG and record.exc_info
                   and isinstance(record.exc_info[1], TimeoutError) for record in caplog.records)
    finally:
        if pending.cancel() and calls:
            finished.wait(timeout=2.0)


@pytest.mark.parametrize(("failure", "debug_message"), [
    pytest.param(RuntimeError("daemon proxy: Resource temporarily unavailable"),
                 "could not refresh coordinate window metadata", id="eagain"),
    pytest.param(BrokenPipeError("MCP transport closed"),
                 "could not refresh coordinate window metadata", id="closed-transport"),
    pytest.param({"isError": True, "data": "session has ended, call start_session"},
                 "list_windows returned an error", id="isError"),
    pytest.param({"structuredContent": {"windows": [{"pid": 101, "window_id": 303}]}},
                 "list_windows did not report the coordinate target", id="missing-target"),
])
def test_coordinate_preflight_unavailable_falls_through(window_driver, monkeypatch, caplog, failure, debug_message):
    backend, _, calls = window_driver
    session = backend._session
    backend.capture(pid=101, window_id=202)
    calls.clear()
    driver_call = session._call_tool_async

    async def window_lookup_failure(name, args):
        if name != "list_windows":
            return await driver_call(name, args)
        calls.append((name, dict(args)))
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(session, "_call_tool_async", window_lookup_failure)
    with caplog.at_level(logging.DEBUG, logger=cua_backend.logger.name):
        result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))

    assert result["ok"] is True
    assert calls == [
        ("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"}),
        ("click", {"pid": 101, "window_id": 202, "button": "left", "x": 12, "y": 25, "session": "test-session"}),
    ]
    assert session._timeout_suspect is False
    assert any(record.levelno == logging.DEBUG and debug_message in record.getMessage() for record in caplog.records)


def test_imageless_vision_refresh_preserves_size_baseline(window_driver, monkeypatch):
    backend, window, calls = window_driver
    first = backend.capture(mode="vision", pid=101, window_id=202)
    assert first.png_b64 == "cG5n"

    window["bounds"]["width"] = 900
    driver_call = backend._session._call_tool_async

    async def imageless_vision(name, args):
        calls.append((name, dict(args)))
        if name == "screenshot":
            return {"images": [], "isError": False}
        if name == "get_window_state":
            return {"data": 'window_id=202 pid=101 elements=0\n[0] AXWindow "First conversation"',
                    "images": [], "structuredContent": {"window_title": window["title"]}}
        return await driver_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", imageless_vision)
    monkeypatch.setattr(backend._session, "_call_tool_via_cli", lambda name, args, timeout: {"images": [], "isError": False})

    refresh = backend.capture(mode="vision", pid=101, window_id=202)
    assert refresh.png_b64 is None
    calls.clear()

    result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))

    assert result["ok"] is False
    assert result["code"] == "stale_coordinate"
    assert "size 800x600 -> 900x600" in result["message"]


def test_markdown_quoted_title_does_not_false_refuse_unchanged_window(window_driver, monkeypatch):
    backend, window, calls = window_driver
    window["app_name"] = "Editor"
    window["title"] = 'Draft "v2"'
    driver_call = backend._session._call_tool_async

    async def markdown_only_gws(name, args):
        if name == "get_window_state":
            calls.append((name, dict(args)))
            return {
                "data": 'window_id=202 pid=101 elements=2\n[0] AXWindow "Draft "v2""\n[7] AXButton "Increment"',
                "images": ["cG5n"],
                "structuredContent": {"window_bounds": dict(window["bounds"])},
            }
        return await driver_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", markdown_only_gws)

    backend.capture(pid=101, window_id=202)
    calls.clear()
    exact_click = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert exact_click["ok"] is True

    window["title"] = 'Draft "v2-renamed"'
    calls.clear()
    exact_stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert exact_stale["ok"] is False
    assert exact_stale["code"] == "stale_coordinate"

    window["title"] = 'Draft "v2"'
    backend.capture(app="Editor")
    calls.clear()
    app_click = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert app_click["ok"] is True

    window["title"] = 'Draft "v3"'
    calls.clear()
    stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert stale["ok"] is False
    assert stale["code"] == "stale_coordinate"


def test_ax_refresh_preserves_prior_screenshot_baseline(window_driver):
    backend, window, calls = window_driver
    first = backend.capture(mode="som", pid=101, window_id=202)
    assert first.png_b64 == "cG5n"

    window["title"] = "Second conversation"
    window["bounds"]["width"] = 900
    backend.capture(mode="ax", pid=101, window_id=202)
    calls.clear()

    result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert result["ok"] is False
    assert result["code"] == "stale_coordinate"


def test_repeated_imageless_captures_refresh_title_baseline(window_driver, monkeypatch):
    backend, window, calls = window_driver
    driver_call = backend._session._call_tool_async

    async def imageless_som(name, args):
        if name == "get_window_state":
            calls.append((name, dict(args)))
            return {
                "data": 'window_id=202 pid=101 elements=2\n(tree in structuredContent.elements)',
                "images": [],
                "structuredContent": {"elements": [{**_WINDOW, "label": window["title"]}, _BUTTON]},
            }
        return await driver_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", imageless_som)

    backend.capture(mode="som", pid=101, window_id=202)
    window["title"] = "Second conversation"
    calls.clear()
    stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert stale["ok"] is False
    assert stale["code"] == "stale_coordinate"

    backend.capture(mode="som", pid=101, window_id=202)
    calls.clear()
    fresh = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert fresh["ok"] is True


def test_vision_cli_fallback_prefers_cli_structured_title_over_stale_mcp_title(window_driver, monkeypatch):
    backend, window, calls = window_driver
    driver_call = backend._session._call_tool_async

    async def mcp_imageless_first(name, args):
        if name == "screenshot":
            return {"images": [], "isError": False}
        if name == "get_window_state":
            calls.append((name, dict(args)))
            return {"data": 'window_id=202 pid=101 elements=0\n[0] AXWindow "First conversation"', "images": []}
        return await driver_call(name, args)

    def cli_fresh_shot(name, args, timeout):
        window["title"] = "Second conversation"
        return {
            "images": ["cG5n"],
            "structuredContent": {
                "elements": [{**_WINDOW, "label": "Second conversation"}, _BUTTON],
                "window_bounds": dict(window["bounds"]),
            },
        }

    monkeypatch.setattr(backend._session, "_call_tool_async", mcp_imageless_first)
    monkeypatch.setattr(backend._session, "_call_tool_via_cli", cli_fresh_shot)

    cap = backend.capture(mode="vision", pid=101, window_id=202)
    assert cap.window_title == "Second conversation"
    calls.clear()

    ok_click = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert ok_click["ok"] is True


def test_imageless_som_refresh_preserves_size_baseline(window_driver, monkeypatch):
    backend, window, calls = window_driver
    first = backend.capture(mode="som", pid=101, window_id=202)
    assert first.png_b64 == "cG5n"

    window["bounds"]["width"] = 900
    driver_call = backend._session._call_tool_async

    async def imageless_som(name, args):
        if name == "get_window_state":
            calls.append((name, dict(args)))
            return {
                "data": 'window_id=202 pid=101 elements=2\n[0] AXWindow "First conversation"\n[7] AXButton "Increment"',
                "images": [],
                "structuredContent": {"window_title": window["title"], "window_bounds": dict(window["bounds"])},
            }
        return await driver_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", imageless_som)

    refresh = backend.capture(mode="som", pid=101, window_id=202)
    assert refresh.png_b64 is None and refresh.elements
    calls.clear()

    result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))

    assert result["ok"] is False
    assert result["code"] == "stale_coordinate"
    assert "size 800x600 -> 900x600" in result["message"]


def test_exact_vision_markdown_title_detects_rename(window_driver, monkeypatch):
    backend, window, calls = window_driver
    window["title"] = 'Draft "v2"'
    driver_call = backend._session._call_tool_async

    async def markdown_vision(name, args):
        if name == "screenshot":
            return {"images": [], "isError": False}
        if name == "get_window_state":
            calls.append((name, dict(args)))
            return {
                "data": 'window_id=202 pid=101 elements=2\n[0] AXWindow "Draft "v2""',
                "images": ["cG5n"],
                "structuredContent": {"window_bounds": dict(window["bounds"])},
            }
        return await driver_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", markdown_vision)

    cap = backend.capture(mode="vision", pid=101, window_id=202)
    assert cap.window_title == 'Draft "v2"'

    window["title"] = 'Draft "v3"'
    calls.clear()
    stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert stale["ok"] is False
    assert stale["code"] == "stale_coordinate"


def test_imageless_som_refresh_preserves_title_when_same_size(window_driver, monkeypatch):
    backend, window, calls = window_driver
    first = backend.capture(mode="som", pid=101, window_id=202)
    assert first.png_b64 == "cG5n"

    window["title"] = "Second conversation"
    driver_call = backend._session._call_tool_async

    async def imageless_som(name, args):
        if name == "get_window_state":
            calls.append((name, dict(args)))
            return {
                "data": 'window_id=202 pid=101 elements=2\n[0] AXWindow "Second conversation"\n[7] AXButton "Increment"',
                "images": [],
                "structuredContent": {"window_title": window["title"], "window_bounds": dict(window["bounds"])},
            }
        return await driver_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", imageless_som)

    refresh = backend.capture(mode="som", pid=101, window_id=202)
    assert refresh.png_b64 is None and refresh.elements
    calls.clear()

    result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert result["ok"] is False
    assert result["code"] == "stale_coordinate"


def test_exact_vision_elements_only_title_detects_rename(window_driver, monkeypatch):
    backend, window, calls = window_driver
    driver_call = backend._session._call_tool_async

    async def elements_only_vision(name, args):
        if name == "screenshot":
            return {"images": [], "isError": False}
        if name == "get_window_state":
            calls.append((name, dict(args)))
            res = _elements_result()
            res["structuredContent"]["elements"] = [{**_WINDOW, "label": "Elements Conversation"}, _BUTTON]
            return res
        return await driver_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", elements_only_vision)

    cap = backend.capture(mode="vision", pid=101, window_id=202)
    assert cap.window_title == "Elements Conversation" and cap.elements == []

    window["title"] = "Renamed Conversation"
    calls.clear()
    stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert stale["ok"] is False
    assert stale["code"] == "stale_coordinate"


def test_takeover_fence_discarded_capture_keeps_prior_coordinate_baseline(window_driver):
    backend, window, calls = window_driver
    _dispatch(backend, "capture", {"pid": 101, "window_id": 202})

    window["title"] = "Second conversation"
    took_over = True

    def _fence():
        if took_over:
            raise RuntimeError("human took over desktop")

    with pytest.raises(RuntimeError, match="human took over desktop"):
        _dispatch(backend, "capture", {"pid": 101, "window_id": 202}, fence=_fence)

    took_over = False
    calls.clear()
    stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}, fence=_fence))
    assert stale["ok"] is False
    assert stale["code"] == "stale_coordinate"

    # Also test capture_after=True on an input action when takeover flips during the follow-up capture.
    backend.capture(pid=101, window_id=202)
    orig_call = backend._session._call_tool_async

    async def mutate_before_followup(name, args):
        if name == "get_window_state":
            window["title"] = "Third conversation"
            took_over_after[0] = True
        return await orig_call(name, args)

    took_over_after = [False]
    backend._session._call_tool_async = mutate_before_followup  # type: ignore[method-assign]

    def _followup_fence():
        if took_over_after[0]:
            raise RuntimeError("human took over during follow-up capture")

    with pytest.raises(RuntimeError, match="human took over during follow-up capture"):
        _dispatch(backend, "click", {"coordinate": [12, 25], "capture_after": True}, fence=_followup_fence)

    took_over_after[0] = False
    stale_after = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}, fence=_followup_fence))
    assert stale_after["ok"] is False
    assert stale_after["code"] == "stale_coordinate"


@pytest.mark.parametrize(("md_title", "next_title"), [
    ('Mail', 'Mail - Renamed'),
    ('Draft "v2"', 'Draft "v3"'),
])
def test_legacy_markdown_window_with_actions_metadata_detects_rename(window_driver, monkeypatch, md_title, next_title):
    backend, window, calls = window_driver
    window["title"] = md_title
    driver_call = backend._session._call_tool_async

    async def markdown_actions_vision(name, args):
        if name == "screenshot":
            return {"images": [], "isError": False}
        if name == "get_window_state":
            calls.append((name, dict(args)))
            return {
                "data": f'window_id=202 pid=101 elements=1\n- [0] AXWindow "{md_title}" [id=doc actions=[raise]]',
                "images": ["cG5n"],
                "structuredContent": {"window_bounds": dict(window["bounds"])},
            }
        return await driver_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", markdown_actions_vision)

    cap = backend.capture(mode="vision", pid=101, window_id=202)
    assert cap.window_title == md_title

    calls.clear()
    ok_click = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert ok_click["ok"] is True

    window["title"] = next_title
    calls.clear()
    stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert stale["ok"] is False
    assert stale["code"] == "stale_coordinate"


def test_takeover_during_capture_response_rolls_back_baseline(window_driver, monkeypatch):
    from tools.computer_use import tool as cua_tool

    backend, window, calls = window_driver
    _dispatch(backend, "capture", {"pid": 101, "window_id": 202})

    window["title"] = "Second conversation"
    took_over = [False]
    orig_response = cua_tool._capture_response

    def flip_during_response(cap, **kwargs):
        res = orig_response(cap, **kwargs)
        took_over[0] = True
        return res

    def _fence():
        if took_over[0]:
            raise RuntimeError("human took over during response formatting")

    monkeypatch.setattr(cua_tool, "_capture_response", flip_during_response)

    with pytest.raises(RuntimeError, match="human took over during response formatting"):
        _dispatch(backend, "capture", {"pid": 101, "window_id": 202}, fence=_fence)

    took_over[0] = False
    calls.clear()
    stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}, fence=_fence))
    assert stale["ok"] is False
    assert stale["code"] == "stale_coordinate"

    backend.capture(pid=101, window_id=202)
    orig_gws = backend._session._call_tool_async

    async def rename_during_followup(name, args):
        if name == "get_window_state":
            window["title"] = "Third conversation"
        return await orig_gws(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", rename_during_followup)
    calls.clear()
    with pytest.raises(RuntimeError, match="human took over during response formatting"):
        _dispatch(backend, "click", {"coordinate": [12, 25], "capture_after": True}, fence=_fence)

    took_over[0] = False
    calls.clear()
    stale_after = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}, fence=_fence))
    assert stale_after["ok"] is False
    assert stale_after["code"] == "stale_coordinate"


def test_takeover_during_capture_response_rolls_back_screenshot_dedup(window_driver, monkeypatch):
    from tools.computer_use import tool as cua_tool

    backend, window, _ = window_driver
    monkeypatch.setattr(cua_tool, "_should_route_through_aux_vision", lambda: False)
    cua_tool._reset_screenshot_dedup()
    try:
        first = _dispatch(backend, "capture", {"pid": 101, "window_id": 202}, session_id="s-dedup")
        assert isinstance(first, dict) and first.get("_multimodal") is True

        window["title"] = "Second conversation"
        took_over = [False]
        orig_response = cua_tool._capture_response

        def flip_after_response(cap, **kwargs):
            res = orig_response(cap, **kwargs)
            took_over[0] = True
            return res

        def _fence():
            if took_over[0]:
                raise RuntimeError("human took over after response")

        monkeypatch.setattr(cua_tool, "_capture_response", flip_after_response)
        with pytest.raises(RuntimeError, match="human took over after response"):
            _dispatch(backend, "capture", {"pid": 101, "window_id": 202}, fence=_fence, session_id="s-dedup")

        took_over[0] = False
        monkeypatch.setattr(cua_tool, "_capture_response", orig_response)
        recap = _dispatch(backend, "capture", {"pid": 101, "window_id": 202}, session_id="s-dedup")
        assert isinstance(recap, dict) and recap.get("_multimodal") is True
    finally:
        cua_tool._reset_screenshot_dedup()


def test_discarded_capture_of_other_window_rolls_back_sticky_target(window_driver, monkeypatch):
    backend, window_a, calls = window_driver
    window_b = {"app_name": "OtherApp", "pid": 303, "window_id": 404, "title": "OtherDoc",
                "bounds": {"x": 50, "y": 50, "width": 640, "height": 480}}
    windows_by_id = {202: window_a, 404: window_b}
    orig_call = backend._session._call_tool_async

    async def multi_window_call(name, args):
        if name == "list_windows":
            calls.append((name, dict(args)))
            pid = args.get("pid")
            matched = [w for w in (window_a, window_b) if pid is None or w["pid"] == pid]
            return {"structuredContent": {"windows": matched}, "isError": False}
        if name == "get_window_state":
            calls.append((name, dict(args)))
            target = windows_by_id[args["window_id"]]
            cap = _elements_result()
            cap["structuredContent"].update(window_title=target["title"], window_bounds=dict(target["bounds"]))
            return cap
        return await orig_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", multi_window_call)

    _dispatch(backend, "capture", {"app": "Demo"})
    assert (backend._active_pid, backend._active_window_id, backend._last_app) == (101, 202, "Demo")

    took_over = [True]

    def _fence():
        if took_over[0]:
            raise RuntimeError("human took over on window B")

    with pytest.raises(RuntimeError, match="human took over on window B"):
        _dispatch(backend, "capture", {"app": "OtherApp"}, fence=_fence)

    assert (backend._active_pid, backend._active_window_id, backend._last_app) == (101, 202, "Demo")
    assert backend._last_target == {"pid": 101, "window_id": 202}
    assert (303, 404) not in backend._coordinate_captures

    window_a["title"] = "Renamed Doc A"
    took_over[0] = False
    calls.clear()
    stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}, fence=_fence))
    assert stale["ok"] is False
    assert stale["code"] == "stale_coordinate"
    assert calls == [("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"})]


def test_capture_failing_after_transport_reset_does_not_resurrect_baselines(window_driver, monkeypatch):
    backend, window, _ = window_driver
    _dispatch(backend, "capture", {"pid": 101, "window_id": 202})
    assert (101, 202) in backend._coordinate_captures

    orig_call = backend._session._call_tool_async

    async def reset_then_fail(name, args):
        if name == "get_window_state":
            backend._handle_transport_reset()
            raise RuntimeError("transport dropped after reset")
        return await orig_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", reset_then_fail)
    with pytest.raises(RuntimeError, match="transport dropped after reset"):
        _dispatch(backend, "capture", {"pid": 101, "window_id": 202})

    assert (101, 202) not in backend._coordinate_captures
    assert backend._active_pid is None
    assert backend._last_target is None

    # Even if focus_app later re-selects that native window without a fresh screenshot, pre-reset metadata must stay gone.
    monkeypatch.setattr(backend._session, "_call_tool_async", orig_call)
    window["title"] = "Renamed after reconnect"
    assert backend.focus_app("Demo").ok is True
    ok_after_focus = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert ok_after_focus["ok"] is True


def _tiny_png_b64(width: int, height: int) -> str:
    import base64
    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    scanlines = (b"\x00" + (b"\x00\x00\x00" * width)) * height
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += _chunk(b"IDAT", zlib.compress(scanlines)) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


@pytest.mark.parametrize("mode", ["vision", "som"])
def test_empty_capture_of_other_window_disarms_sticky_target(window_driver, monkeypatch, mode):
    backend, window_a, calls = window_driver
    window_b = {"app_name": "OtherApp", "pid": 303, "window_id": 404, "title": "OtherDoc",
                "bounds": {"x": 50, "y": 50, "width": 640, "height": 480}}
    orig_call = backend._session._call_tool_async

    async def empty_on_b(name, args):
        if name == "list_windows":
            calls.append((name, dict(args)))
            pid = args.get("pid")
            matched = [w for w in (window_a, window_b) if pid is None or w["pid"] == pid]
            return {"structuredContent": {"windows": matched}, "isError": False}
        if name == "screenshot" and args.get("window_id") == 404:
            return {"images": [], "isError": False}
        if name == "get_window_state" and args.get("window_id") == 404:
            calls.append((name, dict(args)))
            return {"data": "window_id=404 pid=303 elements=0", "images": [], "structuredContent": {"elements": []}}
        return await orig_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", empty_on_b)
    monkeypatch.setattr(backend._session, "_call_tool_via_cli", lambda *a, **kw: {"images": [], "isError": False})

    cap_a = backend.capture(mode="som", app="Demo")
    assert cap_a.elements and (backend._active_pid, backend._active_window_id, backend._last_app) == (101, 202, "Demo")

    empty_b = backend.capture(mode=mode, app="OtherApp")
    assert not empty_b.png_b64 and not empty_b.elements
    assert backend._active_pid is None
    assert backend._active_window_id is None
    assert backend._last_target is None
    assert backend._snapshot_tokens == {}

    calls.clear()
    no_target = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert no_target["ok"] is False
    assert "No active window" in no_target["message"]
    assert not any(name == "click" for name, _ in calls)

    # Retrying an empty capture of the uncaptured window from disarmed state must stay disarmed.
    retry_b = backend.capture(mode=mode, app="OtherApp")
    assert not retry_b.png_b64 and not retry_b.elements
    assert backend._active_pid is None
    assert backend._active_window_id is None
    assert backend._last_target is None
    calls.clear()
    still_no_target = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert still_no_target["ok"] is False
    assert "No active window" in still_no_target["message"]
    assert not any(name == "click" for name, _ in calls)

    window_a["title"] = "Renamed Demo"
    assert backend.focus_app("Demo").ok is True
    calls.clear()
    stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert stale["ok"] is False
    assert stale["code"] == "stale_coordinate"
    assert calls == [("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"})]


def test_rollback_does_not_resurrect_dedup_after_concurrent_session_reset(window_driver, monkeypatch):
    import contextvars
    from tools.computer_use import tool as cua_tool

    backend, _, _ = window_driver
    monkeypatch.setattr(cua_tool, "_should_route_through_aux_vision", lambda: False)
    cua_tool._reset_screenshot_dedup()
    cua_tool._screenshot_dedup_epochs.clear()
    cua_tool._screenshot_dedup_active_calls.clear()
    try:
        assert cua_tool.release_computer_use_session("never-used-1") is False
        assert cua_tool._screenshot_dedup_epochs == {}
        assert cua_tool._screenshot_dedup_active_calls == {}

        sid = "s-reset-race"
        first = _dispatch(backend, "capture", {"pid": 101, "window_id": 202}, session_id=sid)
        assert isinstance(first, dict) and first.get("_multimodal") is True

        def reset_during_fence():
            def _concurrent_new_call():
                cua_tool._reset_screenshot_dedup(cua_tool._scoped_sid(sid))
                cua_tool._screenshot_dedup_check(cua_tool._scoped_sid(sid), "fresh-digest", ("NewApp", "NewWin"))

            contextvars.Context().run(_concurrent_new_call)
            raise RuntimeError("took over after reset")

        with pytest.raises(RuntimeError, match="took over after reset"):
            _dispatch(backend, "capture", {"pid": 101, "window_id": 202}, fence=reset_during_fence, session_id=sid)

        assert cua_tool._last_screenshot_state[cua_tool._scoped_sid(sid)]["digest"] == "fresh-digest"
        next_cap = _dispatch(backend, "capture", {"pid": 101, "window_id": 202}, session_id=sid)
        assert isinstance(next_cap, dict) and next_cap.get("_multimodal") is True

        # If teardown + replacement backend writes BEFORE the old call reaches _capture_response, the old call's
        # stale-epoch dedup write is rejected (both on success and on subsequent rollback).
        cua_tool._reset_screenshot_dedup(cua_tool._scoped_sid(sid))
        orig_response = cua_tool._capture_response
        for should_fail in (False, True):
            took_over = [False]

            def reset_before_response(cap, **kwargs):
                def _concurrent_new_call():
                    cua_tool._reset_screenshot_dedup(cua_tool._scoped_sid(sid))
                    cua_tool._screenshot_dedup_check(
                        cua_tool._scoped_sid(sid), "replacement-digest", ("NewApp", "NewWin"))

                contextvars.Context().run(_concurrent_new_call)
                took_over[0] = True
                return orig_response(cap, **kwargs)

            monkeypatch.setattr(cua_tool, "_capture_response", reset_before_response)
            if should_fail:
                with pytest.raises(RuntimeError, match="post-response fence"):
                    _dispatch(
                        backend, "capture", {"pid": 101, "window_id": 202},
                        fence=lambda: (_ for _ in ()).throw(RuntimeError("post-response fence")) if took_over[0] else None,
                        session_id=sid)
            else:
                res = _dispatch(backend, "capture", {"pid": 101, "window_id": 202}, session_id=sid)
                assert isinstance(res, dict) and res.get("_multimodal") is True
            assert cua_tool._last_screenshot_state[cua_tool._scoped_sid(sid)]["digest"] == "replacement-digest"

        assert cua_tool._screenshot_dedup_epochs == {}
        assert cua_tool._screenshot_dedup_active_calls == {}
    finally:
        cua_tool._reset_screenshot_dedup()
        cua_tool._screenshot_dedup_epochs.clear()
        cua_tool._screenshot_dedup_active_calls.clear()


def test_failed_followup_capture_rolls_back_target_mutated_outside_disarming(window_driver, monkeypatch):
    backend, _, _ = window_driver
    _dispatch(backend, "capture", {"app": "Demo"})
    prior_tokens = dict(backend._snapshot_tokens)

    def mutating_failing_capture(**kwargs):
        backend._set_active_target({"pid": 999, "window_id": 888, "app_name": "WrongApp", "title": "Wrong"})
        backend._last_app = "WrongApp"
        backend._snapshot_tokens = {99: "wrong:99"}
        backend._coordinate_captures[(999, 888)] = cua_backend._CoordinateCapture("Wrong", (100, 100), True)
        raise RuntimeError("followup capture blew up")

    monkeypatch.setattr(backend, "capture", mutating_failing_capture)
    result = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25], "capture_after": True}))
    assert result["ok"] is True
    assert (backend._active_pid, backend._active_window_id, backend._last_app) == (101, 202, "Demo")
    assert backend._last_target == {"pid": 101, "window_id": 202}
    assert backend._snapshot_tokens == prior_tokens
    assert (999, 888) not in backend._coordinate_captures


@pytest.mark.parametrize("mode", ["som", "vision"])
def test_too_small_omitted_screenshot_does_not_replace_coordinate_baseline(window_driver, monkeypatch, mode):
    from tools.computer_use import tool as cua_tool

    backend, window, calls = window_driver
    monkeypatch.setattr(cua_tool, "_should_route_through_aux_vision", lambda: False)
    _dispatch(backend, "capture", {"pid": 101, "window_id": 202})

    tiny_b64 = _tiny_png_b64(4, 4)
    window["title"] = "Second conversation"
    window["bounds"]["width"] = 900
    orig_call = backend._session._call_tool_async

    async def tiny_image_call(name, args):
        if name == "screenshot":
            return {"images": [], "isError": False}
        if name == "get_window_state":
            calls.append((name, dict(args)))
            res = _elements_result()
            res["images"] = [tiny_b64]
            res["structuredContent"].update(window_title=window["title"], window_bounds=dict(window["bounds"]))
            if mode == "vision":
                res["structuredContent"]["elements"] = []
            return res
        return await orig_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", tiny_image_call)
    payload = json.loads(_dispatch(backend, "capture", {"mode": mode, "pid": 101, "window_id": 202}))
    assert "screenshot omitted: 4x4" in payload["summary"]

    # Subsequent click still compares against the first delivered 800x600 / "First conversation" baseline.
    calls.clear()
    stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}))
    assert stale["ok"] is False
    assert stale["code"] == "stale_coordinate"
    assert calls == [("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"})]


@pytest.mark.parametrize("mode", ["som", "vision"])
def test_vision_unavailable_fallback_preserves_prior_screenshot_baseline(window_driver, monkeypatch, mode):
    from tools.computer_use import tool as cua_tool

    backend, window, calls = window_driver
    monkeypatch.setattr(cua_tool, "_should_route_through_aux_vision", lambda: False)
    cua_tool._reset_screenshot_dedup()
    try:
        sid = "s-aux-fallback"
        first = _dispatch(backend, "capture", {"pid": 101, "window_id": 202}, session_id=sid)
        assert isinstance(first, dict) and first.get("_multimodal") is True

        window["title"] = "Second conversation"
        window["bounds"]["width"] = 900
        monkeypatch.setattr(cua_tool, "_should_route_through_aux_vision", lambda: True)
        monkeypatch.setattr(cua_tool, "_route_capture_through_aux_vision", lambda *a, **k: None)

        for _ in range(2):
            degraded = json.loads(_dispatch(backend, "capture", {"mode": mode, "pid": 101, "window_id": 202}, session_id=sid))
            assert degraded["vision_unavailable"] is True
            assert "screen_unchanged" not in degraded

        calls.clear()
        stale = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}, session_id=sid))
        assert stale["ok"] is False
        assert stale["code"] == "stale_coordinate"
        assert calls == [("list_windows", {"on_screen_only": True, "pid": 101, "session": "test-session"})]
    finally:
        cua_tool._reset_screenshot_dedup()


def test_vision_unavailable_on_other_uncaptured_window_disarms_sticky_target(window_driver, monkeypatch):
    from tools.computer_use import tool as cua_tool

    backend, window_a, calls = window_driver
    window_b = {"app_name": "OtherApp", "pid": 303, "window_id": 404, "title": "OtherDoc",
                "bounds": {"x": 50, "y": 50, "width": 640, "height": 480}}
    orig_call = backend._session._call_tool_async

    async def multi_window_vision(name, args):
        if name == "list_windows":
            calls.append((name, dict(args)))
            pid = args.get("pid")
            matched = [w for w in (window_a, window_b) if pid is None or w["pid"] == pid]
            return {"structuredContent": {"windows": matched}, "isError": False}
        if name == "screenshot":
            return {"images": [], "isError": False}
        if name == "get_window_state":
            calls.append((name, dict(args)))
            target = window_b if args["window_id"] == 404 else window_a
            cap = _elements_result()
            cap["structuredContent"].update(window_title=target["title"], window_bounds=dict(target["bounds"]), elements=[])
            return cap
        return await orig_call(name, args)

    monkeypatch.setattr(backend._session, "_call_tool_async", multi_window_vision)
    monkeypatch.setattr(cua_tool, "_should_route_through_aux_vision", lambda: False)
    cua_tool._reset_screenshot_dedup()
    try:
        sid = "s-aux-fallback"
        assert isinstance(_dispatch(backend, "capture", {"mode": "vision", "app": "Demo"}, session_id=sid), dict)

        monkeypatch.setattr(cua_tool, "_should_route_through_aux_vision", lambda: True)
        monkeypatch.setattr(cua_tool, "_route_capture_through_aux_vision", lambda *a, **k: None)
        for _ in range(2):
            degraded_b = json.loads(_dispatch(backend, "capture", {"mode": "vision", "app": "OtherApp"}, session_id=sid))
            assert degraded_b["vision_unavailable"] is True
            assert "screen_unchanged" not in degraded_b
            assert backend._active_pid is None
            assert (303, 404) not in backend._coordinate_captures

        no_target = json.loads(_dispatch(backend, "click", {"coordinate": [12, 25]}, session_id=sid))
        assert no_target["ok"] is False
        assert "No active window" in no_target["message"]
    finally:
        cua_tool._reset_screenshot_dedup()


def test_admitted_call_releasing_mid_flight_cannot_repopulate_dedup_after_teardown(window_driver, monkeypatch):
    import threading
    from tests.bot_desktop_lease import reset_lease
    from tests.computer_use_fakes import reset_backend
    from tools.bot_desktop import lease
    from tools.computer_use import tool as cua_tool

    backend, _, _ = window_driver
    reset_backend()
    reset_lease()
    monkeypatch.setattr(cua_tool, "_new_backend", lambda mode: backend)
    monkeypatch.setattr(cua_tool, "_should_route_through_aux_vision", lambda: False)
    monkeypatch.setattr(cua_tool, "_request_approval", lambda *a, **k: None)
    monkeypatch.setattr(backend, "start", lambda: None)
    monkeypatch.setattr(backend, "stop", lambda: None)
    cua_tool._reset_screenshot_dedup()
    cua_tool._screenshot_dedup_epochs.clear()
    cua_tool._screenshot_dedup_active_calls.clear()
    try:
        sid = "s-admit-release"
        scoped = cua_tool._scoped_sid(sid)
        orig_assert = lease.assert_agent_may_act
        orig_detach = cua_tool._detach_locked

        for write_replacement in (False, True):
            call_count = [0]
            detached = threading.Event()
            releaser: list[threading.Thread] = []

            def wrapped_detach(key):
                res = orig_detach(key)
                if key == scoped:
                    if write_replacement:
                        cua_tool._screenshot_dedup_check(scoped, "replacement-frame", ("Demo", "First conversation"))
                    detached.set()
                return res

            def release_after_admission():
                call_count[0] += 1
                res = orig_assert()
                # 2nd check runs inside `with call:` after `_backend_for_call` admitted `backend` and before rollback entry.
                if call_count[0] == 2:
                    t = threading.Thread(target=cua_tool.release_computer_use_session, args=(sid,), daemon=True)
                    t.start()
                    releaser.append(t)
                    assert detached.wait(timeout=5.0)
                return res

            monkeypatch.setattr(cua_tool, "_detach_locked", wrapped_detach)
            monkeypatch.setattr(lease, "assert_agent_may_act", release_after_admission)

            out = cua_tool.handle_computer_use({"action": "capture", "pid": 101, "window_id": 202}, session_id=sid)
            assert isinstance(out, dict) and out.get("_multimodal") is True
            for t in releaser:
                t.join(timeout=5.0)
                assert not t.is_alive()

            if write_replacement:
                assert cua_tool._last_screenshot_state[scoped]["digest"] == "replacement-frame"
            else:
                assert scoped not in cua_tool._last_screenshot_state
            assert cua_tool._screenshot_dedup_epochs == {}
            assert cua_tool._screenshot_dedup_active_calls == {}
    finally:
        reset_backend()
        reset_lease()
        cua_tool._reset_screenshot_dedup()
        cua_tool._screenshot_dedup_epochs.clear()
        cua_tool._screenshot_dedup_active_calls.clear()


@pytest.mark.parametrize("same_pixels", [True, False])
def test_backend_replacement_during_aux_vision_prevents_false_dedup_and_rollback_clobber(monkeypatch, same_pixels):
    import threading
    from tests.bot_desktop_lease import reset_lease
    from tests.computer_use_fakes import reset_backend
    from tools.computer_use import tool as cua_tool

    window = {"app_name": "Demo", "pid": 101, "window_id": 202, "title": "First conversation",
              "bounds": {"x": 0, "y": 0, "width": 800, "height": 600}}

    def make_driver_backend(image_b64: str):
        backend = _backend(monkeypatch)
        session = backend._session

        async def call_tool(name, args):
            if name == "get_window_state":
                capture = _elements_result()
                capture["images"] = [image_b64]
                capture["structuredContent"].update(window_title=window["title"], window_bounds=dict(window["bounds"]))
                return capture
            if name == "list_windows":
                return {"structuredContent": {"windows": [window]}, "isError": False}
            return {"data": "delivered", "isError": False}

        monkeypatch.setattr(session, "_call_tool_async", call_tool)
        monkeypatch.setattr(session, "_call_tool_via_cli",
                            lambda *a, **k: pytest.fail("unexpected CLI fallback"))
        monkeypatch.setattr(session, "_recreate_session",
                            lambda *a, **k: pytest.fail("unexpected session recreation"))
        session._tool_schemas["list_windows"] = {"properties": {"pid": {"type": "integer"}}}
        session._declared_session_id = backend._session_id
        session._started = True
        session._bridge.start()
        return backend

    backend_1 = make_driver_backend("cG5n")
    backend_2 = make_driver_backend("cG5n" if same_pixels else "cG5nLXJlcGxhY2VtZW50")
    created_backends = iter([backend_1, backend_2])

    reset_backend()
    reset_lease()
    cua_tool._reset_screenshot_dedup()
    cua_tool._screenshot_dedup_epochs.clear()
    cua_tool._screenshot_dedup_active_calls.clear()

    mode_state = ["standard"]
    use_aux_vision = [True]
    monkeypatch.setattr(cua_tool, "_new_backend", lambda mode: next(created_backends))
    monkeypatch.setattr(cua_tool, "_cua_permission_mode", lambda sid="": mode_state[0])
    monkeypatch.setattr(cua_tool, "_should_route_through_aux_vision", lambda: use_aux_vision[0])
    monkeypatch.setattr(cua_tool, "_request_approval", lambda *a, **k: None)
    monkeypatch.setattr(backend_1, "start", lambda: None)
    monkeypatch.setattr(backend_1, "stop", lambda: None)
    monkeypatch.setattr(backend_2, "start", lambda: None)
    monkeypatch.setattr(backend_2, "stop", lambda: None)

    try:
        sid = "s-replace-aux"
        scoped = cua_tool._scoped_sid(sid)
        in_aux_vision = threading.Event()
        release_aux_vision = threading.Event()
        detached = threading.Event()
        orig_detach = cua_tool._detach_locked
        call1_result: list[object] = []

        def fake_aux_vision(*args, **kwargs):
            in_aux_vision.set()
            assert release_aux_vision.wait(timeout=5.0)

        def wrapped_detach(key):
            res = orig_detach(key)
            if key == scoped:
                detached.set()
            return res

        monkeypatch.setattr(cua_tool, "_route_capture_through_aux_vision", fake_aux_vision)
        monkeypatch.setattr(cua_tool, "_detach_locked", wrapped_detach)

        t_call1 = threading.Thread(
            target=lambda: call1_result.append(
                cua_tool.handle_computer_use({"action": "capture", "pid": 101, "window_id": 202}, session_id=sid)),
            daemon=True,
        )
        t_call1.start()
        assert in_aux_vision.wait(timeout=5.0)

        # Trigger backend replacement while Call 1 still holds backend_1's call_lock in aux vision.
        mode_state[0] = "unrestricted"
        t_replace = threading.Thread(target=cua_tool._get_backend, args=(sid,), daemon=True)
        t_replace.start()
        assert detached.wait(timeout=5.0)

        # Call 3 lands on backend_2 before Call 1 finishes aux vision and rolls back dedup.
        use_aux_vision[0] = False
        out_3 = cua_tool.handle_computer_use({"action": "capture", "pid": 101, "window_id": 202}, session_id=sid)
        assert isinstance(out_3, dict) and out_3.get("_multimodal") is True
        replacement_digest = cua_tool._last_screenshot_state[scoped]["digest"]

        release_aux_vision.set()
        t_call1.join(timeout=5.0)
        t_replace.join(timeout=5.0)
        assert not t_call1.is_alive() and not t_replace.is_alive()

        assert len(call1_result) == 1 and isinstance(call1_result[0], str)
        assert json.loads(call1_result[0])["vision_unavailable"] is True
        assert cua_tool._last_screenshot_state[scoped]["digest"] == replacement_digest
        assert cua_tool._screenshot_dedup_epochs == {}
        assert cua_tool._screenshot_dedup_active_calls == {}
    finally:
        backend_1._session._bridge.stop()
        backend_2._session._bridge.stop()
        reset_backend()
        reset_lease()
        cua_tool._reset_screenshot_dedup()
        cua_tool._screenshot_dedup_epochs.clear()
        cua_tool._screenshot_dedup_active_calls.clear()
