"""Regression for #147082: only delivered screenshots may suppress later captures."""

import base64
import contextlib
import json
import struct
import threading
import time
import zlib
from unittest.mock import Mock, patch

import pytest

import tools.computer_use.tool as cu_tool
from bots.desktop import lease, runtime
from tests.bot_desktop_lease import reset_lease
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_assistant_msg, _mock_tool_call
from tests.computer_use_fakes import NoopBackend
from tests.waiting import wait_until
from tools.computer_use.backend import CaptureResult
from tools.context import set_interrupt

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery


def _png_b64(seed: int = 1) -> str:
    width = height = 64
    raw = b"".join(
        b"\x00" + bytes(((x + y + seed) % 256) for x in range(width * 3))
        for y in range(height)
    )

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def _is_multimodal(response) -> bool:
    return isinstance(response, dict) and response.get("_multimodal") is True


def _make_agent():
    from run_agent import AIAgent

    agent = object.__new__(AIAgent)
    agent.session_id = "s1"
    agent.provider = "test-provider"
    agent.model = "test-model"
    agent._no_list_tool_content_models = set()
    agent._image_rejecting_models = set()
    agent._vprint = lambda *a, **kw: None
    agent.log_prefix = ""
    return agent


@pytest.fixture
def capture(monkeypatch):
    cu_tool._reset_screenshot_dedup()
    reset_lease()
    frame = CaptureResult(
        mode="som", width=64, height=64, png_b64=_png_b64(),
        elements=[], app="kate", window_title="notes",
    )
    backend = NoopBackend()
    backend.capture = lambda **kw: frame
    monkeypatch.setattr(
        cu_tool,
        "_backend_for_call",
        lambda session_id="", device_task=None: contextlib.nullcontext(backend),
    )
    monkeypatch.setattr(runtime, "ensure_started_for_tool", lambda: None)
    monkeypatch.setattr(cu_tool, "_should_route_through_aux_vision", lambda: False)
    monkeypatch.setattr(cu_tool, "_persist_capture_image", lambda cap: None)
    yield lambda: cu_tool.handle_computer_use({"action": "capture", "mode": "som"}, session_id="s1")
    cu_tool._reset_screenshot_dedup()
    reset_lease()


def test_aux_failure_retries_identical_capture(capture, monkeypatch):
    router = Mock(return_value=None)
    monkeypatch.setattr(cu_tool, "_should_route_through_aux_vision", lambda: True)
    monkeypatch.setattr(cu_tool, "_route_capture_through_aux_vision", router)

    first = json.loads(capture())
    second = json.loads(capture())

    assert first["vision_unavailable"] is True
    assert "screen_unchanged" not in second
    assert second["vision_unavailable"] is True
    assert router.call_count == 2


def test_aux_delivery_dedups_identical_capture(capture, monkeypatch):
    delivered = json.dumps({"vision_analysis": "A blank editor window."})
    router = Mock(return_value=delivered)
    monkeypatch.setattr(cu_tool, "_should_route_through_aux_vision", lambda: True)
    monkeypatch.setattr(cu_tool, "_route_capture_through_aux_vision", router)

    assert capture() == delivered
    assert json.loads(capture())["screen_unchanged"] is True
    assert router.call_count == 1


def test_multimodal_delivery_dedups_identical_capture(capture):
    assert _is_multimodal(capture())
    assert json.loads(capture())["screen_unchanged"] is True


def test_post_dispatch_takeover_redelivers_identical_capture(capture, monkeypatch):
    dispatch = cu_tool._dispatch

    def dispatch_then_takeover(*args, **kwargs):
        result = dispatch(*args, **kwargs)
        assert _is_multimodal(result)
        lease.acquire("human")
        lease.release("human")
        return result

    monkeypatch.setattr(cu_tool, "_dispatch", dispatch_then_takeover)
    refused = json.loads(capture())
    assert refused["code"] == "human_has_control"
    monkeypatch.setattr(cu_tool, "_dispatch", dispatch)

    assert _is_multimodal(capture())


@pytest.mark.parametrize("remember_model", [True, False])
def test_stripped_tool_image_redelivers_identical_capture(capture, remember_model):
    agent = _make_agent()
    result = capture()
    assert _is_multimodal(result)
    messages = [{
        "role": "tool", "name": "computer_use", "tool_call_id": "capture",
        "content": result["content"],
    }]

    assert agent._try_strip_image_parts_from_tool_messages(messages, remember_model=remember_model) is True
    assert isinstance(messages[0]["content"], str)
    assert _is_multimodal(capture())


@pytest.mark.parametrize("downgrade", ["non_vision", "provider", "cached"])
def test_downgraded_tool_image_redelivers_identical_capture(capture, monkeypatch, downgrade):
    agent = _make_agent()
    monkeypatch.setattr(agent, "_model_supports_vision", lambda: downgrade != "non_vision")
    monkeypatch.setattr(agent, "_provider_supports_vision_tool_messages", lambda: downgrade != "provider")
    if downgrade == "cached":
        agent._no_list_tool_content_models.add((agent.provider, agent.model))
    result = capture()
    assert _is_multimodal(result)

    content = agent._tool_result_content_for_active_model("computer_use", result)

    assert isinstance(content, str)
    if downgrade == "non_vision":
        assert "error" in json.loads(content)
    else:
        assert content == result["text_summary"]
    assert _is_multimodal(capture())


def _tool_row(result):
    return {"role": "tool", "name": "computer_use", "tool_call_id": "capture", "content": result["content"]}


def _recover(agent, api_messages, error):
    from agent.turn_recovery import recover_before_classification

    class Rejected(Exception):
        status_code = 400

    retry, _ = recover_before_classification(
        agent, Rejected(error), messages=[], api_messages=api_messages, api_kwargs={}, active_system_prompt="")
    assert retry is True


def _strip_for_rejecting_model(agent, api_messages):
    from agent.message_sanitization import strip_images_for_rejecting_model

    assert strip_images_for_rejecting_model(agent, api_messages) is True


def _strip_after_rejection(agent, api_messages):
    _recover(agent, api_messages, "this model does not support images")
    _strip_for_rejecting_model(agent, api_messages)


def _strip_with_cached_rejection(agent, api_messages):
    agent._image_rejecting_models.add((agent.provider, agent.model))
    _strip_for_rejecting_model(agent, api_messages)


def _strip_corrupt(agent, api_messages):
    _recover(agent, api_messages, "failed to decode image")


_REQUEST_STRIPS = [_strip_after_rejection, _strip_with_cached_rejection, _strip_corrupt]


@pytest.mark.parametrize("strip", _REQUEST_STRIPS)
def test_request_strip_redelivers_identical_capture(capture, strip):
    result = capture()
    assert _is_multimodal(result)
    messages = [_tool_row(result)]

    strip(_make_agent(), messages)

    assert "image_url" not in str(messages)
    assert _is_multimodal(capture())


@pytest.mark.parametrize("strip", _REQUEST_STRIPS)
def test_stripping_a_user_image_keeps_the_delivered_capture(capture, strip):
    """An aux-described screen was delivered as text; dropping an old attachment must not buy a second description."""
    assert _is_multimodal(capture())

    strip(_make_agent(), [{"role": "user", "content": [
        {"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}])

    assert json.loads(capture())["screen_unchanged"] is True


def _run_capture_call(agent, capture, path):
    messages = []
    call = _mock_assistant_msg(content="", tool_calls=[_mock_tool_call(name="computer_use", arguments="{}", call_id="c1")])
    with patch("tools.calls.handle_function_call", side_effect=lambda *a, **kw: capture()):
        getattr(agent, f"_execute_tool_calls_{path}")(call, messages, "task-1")
    (row,) = [m for m in messages if m.get("role") == "tool"]
    return str(row["content"])


@pytest.mark.parametrize("path", ["sequential", "concurrent"])
@pytest.mark.parametrize("cause", ["stop", "timeout"])
def test_abandoned_capture_is_not_counted_as_delivered(agent, capture, monkeypatch, path, cause):
    describing, release, recorded = threading.Event(), threading.Event(), threading.Event()
    described = json.dumps({"vision_analysis": "A blank editor window."})

    def slow_description(*args, **kwargs):
        describing.set()
        release.wait(30)
        return described

    def stop_once_describing():
        assert describing.wait(10)
        agent.interrupt()

    record = cu_tool._screenshot_dedup_record
    monkeypatch.setattr(cu_tool, "_screenshot_dedup_record", lambda *a: (record(*a), recorded.set()))
    monkeypatch.setattr(cu_tool, "_should_route_through_aux_vision", lambda: True)
    monkeypatch.setattr(cu_tool, "_route_capture_through_aux_vision", slow_description)
    if cause == "timeout":
        # A busy runner can expire the call before the worker even captures.
        # Hold only the executor clock until the description is in flight.
        clock = Mock(wraps=time)
        started = time.monotonic()
        clock.monotonic.side_effect = lambda: time.monotonic() if describing.is_set() else started
        monkeypatch.setattr("agent.tool_executor.time", clock)
        monkeypatch.setattr("agent.tool_dispatch_helpers._extend_tool_timeout", lambda name, default: default)
        monkeypatch.setattr("agent.tool_executor._resolve_sequential_tool_timeout", lambda: 2.0)
        monkeypatch.setattr("agent.tool_executor._resolve_concurrent_tool_timeout", lambda: 2.0)
    stopper = threading.Thread(target=stop_once_describing, daemon=True)
    try:
        if cause == "stop":
            stopper.start()
        reported = _run_capture_call(agent, capture, path)
        assert describing.is_set()
        if cause == "timeout":
            assert "timed out" in reported
        assert "vision_analysis" not in reported
        agent.clear_interrupt()  # the next turn starts while the worker is still waiting on the description
        release.set()
        assert recorded.wait(10)
        wait_until(lambda: not agent._tool_worker_threads, timeout=10)
    finally:
        release.set()
        set_interrupt(False)

    assert capture() == described


@pytest.mark.parametrize("path", ["sequential", "concurrent"])
def test_completed_capture_call_still_dedups(agent, capture, path):
    assert "screen_unchanged" not in _run_capture_call(agent, capture, path)
    assert "screen_unchanged" in _run_capture_call(agent, capture, path)


def test_count_limit_redelivers_a_dropped_capture_once_there_is_room(capture):
    """A screenshot the image-count cap dropped was never seen, so it is delivered again, but not while the
    user's own upload fills the ceiling: that capture would be dropped too, on every try."""
    from agent.image_count_limit import apply_learned_image_count_limit

    agent = _make_agent()
    agent._image_count_limits = {(agent.provider, agent.model): 1}
    result = capture()
    assert _is_multimodal(result)

    upload = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}
    assert apply_learned_image_count_limit(agent, [upload, _tool_row(result)]) == 1
    assert json.loads(capture())["screen_unchanged"] is True

    apply_learned_image_count_limit(agent, [upload, _tool_row(result), {"role": "user", "content": "and now?"}])
    assert _is_multimodal(capture())
