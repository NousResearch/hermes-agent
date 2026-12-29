"""Tests for child agent isolation — structured error types and _run_single_child integration.

Ported from tools/delegate_tool.py to the current agent.subagents layout:
``_run_single_child`` lives in ``agent.subagents.spawn`` and its timeout/error
result entries are assembled in ``agent.subagents.child_run``.
"""

import json
import threading
import time
from types import SimpleNamespace

import pytest

from agent.subagents.child_isolation import ChildErrorType, ChildResult, format_child_error


# ---------------------------------------------------------------------------
# ChildResult / ChildErrorType unit tests
# ---------------------------------------------------------------------------

class TestChildResult:
    def test_success_to_dict(self):
        r = ChildResult(success=True, task_index=0, summary="done")
        d = r.to_dict()
        assert d["success"] is True
        assert d["summary"] == "done"
        assert "error" not in d  # None values stripped

    def test_timeout_to_dict(self):
        r = ChildResult(
            success=False, task_index=1, status="timeout",
            error="timed out", error_type="timeout",
        )
        d = r.to_dict()
        assert d["success"] is False
        assert d["error_type"] == "timeout"

    def test_to_json_roundtrip(self):
        r = ChildResult(success=True, task_index=0, summary="done")
        data = json.loads(r.to_json())
        assert data["success"] is True
        assert data["summary"] == "done"

    def test_child_role_in_dict(self):
        r = ChildResult(success=True, child_role="leaf")
        d = r.to_dict()
        assert d["child_role"] == "leaf"


class TestChildErrorType:
    def test_enum_values(self):
        assert ChildErrorType.TIMEOUT.value == "timeout"
        assert ChildErrorType.CRASH.value == "crash"
        assert ChildErrorType.INTERRUPTED.value == "interrupted"
        assert ChildErrorType.DEPTH_LIMIT.value == "depth_limit"


class TestFormatChildError:
    def test_timeout_message(self):
        r = ChildResult(
            success=False, status="timeout", error_type="timeout",
            duration_seconds=120.0, error="timed out",
        )
        msg = format_child_error(r)
        assert "120" in msg
        assert "timed out" in msg.lower()

    def test_crash_message_mentions_parent(self):
        r = ChildResult(
            success=False, status="error", error_type="crash",
            error="Something broke",
        )
        msg = format_child_error(r)
        assert "crashed" in msg.lower()
        assert "parent" in msg.lower()

    def test_success_returns_empty(self):
        r = ChildResult(success=True, status="completed")
        assert format_child_error(r) == ""


# ---------------------------------------------------------------------------
# _run_single_child integration tests — stub child agents
# ---------------------------------------------------------------------------

class _StubChild:
    """Minimal stand-in for an AIAgent subagent, mirroring the current child contract."""

    def __init__(self, *, role="leaf", result=None, error=None, hang=0.0, api_calls=1):
        self.tool_progress_callback = None
        self._credential_pool = None
        self._delegate_saved_tool_names = []
        self._delegate_role = role
        self._delegate_depth = 1
        self._subagent_id = None
        self.session_id = "stub-child"
        self.model = "test/model"
        self._result = result or {
            "final_response": "done",
            "completed": True,
            "interrupted": False,
            "api_calls": 3,
            "messages": [],
        }
        self._error = error
        self._hang = hang
        self._calls = api_calls
        self._activity_ts = time.time()
        self._stop = threading.Event()
        self.stop_signalled = False
        self.closed = False

    def run_conversation(self, **_kwargs):
        if self._error is not None:
            raise self._error
        if self._hang:
            self._stop.wait(self._hang)
            return {"final_response": "", "completed": False, "api_calls": 0, "messages": []}
        return dict(self._result)

    def get_activity_summary(self):
        return {
            "api_call_count": self._calls,
            "current_tool": None,
            "last_activity_ts": self._activity_ts,
            "max_iterations": 50,
        }

    def interrupt(self, *_args, **_kwargs):
        self.stop_signalled = True
        self._stop.set()

    def hard_interrupt(self, *_args, **_kwargs):
        self.stop_signalled = True
        self._stop.set()

    def close(self):
        self.closed = True


def _make_parent(child):
    return SimpleNamespace(
        session_id="parent", _current_task_id=None, _active_children=[child],
        _active_children_lock=threading.Lock(), _touch_activity=lambda _d: None,
        _interrupt_requested=False,
    )


@pytest.fixture()
def run_child(monkeypatch):
    from agent.subagents import spawn as delegate

    def _run(child, *, cap=30):
        monkeypatch.setattr("agent.subagents.child_run._get_child_timeout", lambda: cap)
        monkeypatch.setattr("agent.subagents.child_run._get_worktree_isolation", lambda: False)
        monkeypatch.setattr(
            "agent.subagents.child_run._dump_subagent_timeout_diagnostic",
            lambda **_kwargs: None,
        )
        return delegate._run_single_child(0, "test goal", child=child, parent_agent=_make_parent(child))

    return _run


class TestRunSingleChild:
    def test_success_returns_child_role(self, run_child):
        child = _StubChild(role="orchestrator")
        result = run_child(child)

        assert result["status"] == "completed"
        assert result.get("_child_role") == "orchestrator" or result.get("child_role") == "orchestrator"
        assert child.closed is True

    def test_timeout_returns_child_result_type(self, run_child):
        child = _StubChild(hang=5.0)
        result = run_child(child, cap=0.1)

        assert result["status"] == "timeout"
        assert result["error_type"] == "timeout"
        assert result["success"] is False
        assert child.stop_signalled is True
        assert result["_child_role"] == "leaf"

    def test_crash_returns_child_result_type(self, run_child):
        child = _StubChild(error=RuntimeError("child exploded"))
        result = run_child(child)

        assert result["status"] == "error"
        assert result["error_type"] == "crash"
        assert result["success"] is False
        assert "child exploded" in result["error"]

    def test_heartbeat_starts_and_stops(self, run_child):
        child = _StubChild()
        parent = _make_parent(child)
        touches = []
        parent._touch_activity = lambda _d: touches.append(time.monotonic())
        from agent.subagents import spawn as delegate

        # The run completes (heartbeat thread joined in cleanup) and leaves no
        # live heartbeat tampering with the parent afterwards.
        result = delegate._run_single_child(0, "test goal", child=child, parent_agent=parent)
        assert result["status"] == "completed"
        count_after_run = len(touches)
        time.sleep(0.05)
        assert len(touches) == count_after_run

    def test_child_close_called(self, run_child):
        child = _StubChild()
        run_child(child)
        assert child.closed is True

    def test_keyboard_interrupt_not_swallowed(self, run_child):
        child = _StubChild(error=KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            run_child(child)
