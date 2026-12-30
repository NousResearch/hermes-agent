"""Regression tests for stale provider diagnostics reaching delegation parents."""

from unittest.mock import MagicMock

from agent.chat_completion_helpers import _report_stale_nonstream_kill
from agent.subagents.progress import _build_child_progress_callback


class _ChildAgent:
    provider = "test-provider"
    model = "test-model"
    tool_progress_callback = None

    def __init__(self):
        self.status = []

    def _buffer_diagnostic_status(self, value):
        self.status.append(value)


def _make_child(parent, goal, subagent_id, parent_id):
    child_cb = _build_child_progress_callback(
        0, goal, parent, subagent_id=subagent_id, parent_id=parent_id)
    child = _ChildAgent()
    child.tool_progress_callback = child_cb
    return child


def test_stale_nonstream_kill_relays_identity_preserving_thinking():
    parent = MagicMock()
    parent._delegate_spinner = None
    parent_cb = MagicMock()
    parent.tool_progress_callback = parent_cb
    child = _make_child(parent, "stale child goal", "sub-1", "parent-1")

    _report_stale_nonstream_kill(child, {"model": "test-model"}, 300, 300)

    # Diagnostic buffered once, describes the timeout, never promises a retry.
    assert len(child.status) == 1
    assert "300s" in child.status[0]
    assert "retrying" not in child.status[0]

    # Exactly one relay through the real child relay, as a thinking event.
    assert parent_cb.call_count == 1
    call = parent_cb.call_args
    assert call.args[0] == "subagent.thinking"
    kwargs = call.kwargs
    assert kwargs.get("goal") == "stale child goal"
    assert kwargs.get("task_index") == 0
    assert kwargs.get("subagent_id") == "sub-1"
    assert kwargs.get("parent_id") == "parent-1"
    preview = kwargs.get("preview") or (call.args[2] if len(call.args) > 2 else "")
    assert "No response from provider for 300s" in preview
    assert "test-model" in preview


def test_stale_nonstream_kill_without_child_callback_still_buffers():
    parent = MagicMock()
    parent._delegate_spinner = None
    parent.tool_progress_callback = None
    child = _make_child(parent, "stale child goal", "sub-1", "parent-1")
    child.tool_progress_callback = None

    _report_stale_nonstream_kill(child, {"model": "test-model"}, 120, 300)

    assert len(child.status) == 1
    assert "120s" in child.status[0]
    assert "retrying" not in child.status[0]
