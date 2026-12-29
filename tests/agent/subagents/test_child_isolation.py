"""Tests for child agent isolation — typed outcome fields on child result entries.

Every terminal entry built by ``_run_single_child`` (and fabricated entries
from the batch aggregator) is stamped through
``agent.subagents.child_isolation.apply_child_outcome`` so ``success`` and
``error_type`` are consistent across completed, failed, interrupted, cancelled,
blocked, timeout, and crash outcomes.
"""

import threading
import time
from types import SimpleNamespace

import pytest

from agent.subagents.child_isolation import ChildErrorType, apply_child_outcome


# ---------------------------------------------------------------------------
# ChildErrorType / apply_child_outcome unit tests
# ---------------------------------------------------------------------------

class TestChildErrorType:
    def test_enum_values(self):
        assert ChildErrorType.TIMEOUT.value == "timeout"
        assert ChildErrorType.CRASH.value == "crash"
        assert ChildErrorType.FAILED.value == "failed"
        assert ChildErrorType.INTERRUPTED.value == "interrupted"
        assert ChildErrorType.CANCELLED.value == "cancelled"
        assert ChildErrorType.BLOCKED.value == "blocked"


class TestApplyChildOutcome:
    def test_completed_entry_is_success(self):
        entry = {"status": "completed", "error_type": "stale"}
        assert apply_child_outcome(entry) is entry
        assert entry["success"] is True
        assert "error_type" not in entry

    @pytest.mark.parametrize(("status", "expected"), [
        ("timeout", "timeout"),
        ("error", "crash"),
        ("failed", "failed"),
        ("interrupted", "interrupted"),
        ("cancelled", "cancelled"),
        ("blocked", "blocked"),
    ])
    def test_failure_statuses_map_to_error_type(self, status, expected):
        entry = {"status": status}
        apply_child_outcome(entry)
        assert entry["success"] is False
        assert entry["error_type"] == expected

    def test_unknown_status_is_failure_without_invented_type(self):
        entry = {"status": "mystery", "error_type": "crash"}
        apply_child_outcome(entry)
        assert entry["success"] is False
        assert "error_type" not in entry

    def test_idempotent(self):
        entry = {"status": "failed"}
        apply_child_outcome(entry)
        snapshot = dict(entry)
        apply_child_outcome(entry)
        assert entry == snapshot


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
    def test_success_returns_child_role_and_success_flag(self, run_child):
        child = _StubChild(role="orchestrator")
        result = run_child(child)

        assert result["status"] == "completed"
        assert result["success"] is True
        assert "error_type" not in result
        assert result.get("_child_role") == "orchestrator"
        assert child.closed is True

    def test_timeout_returns_typed_error(self, run_child):
        child = _StubChild(hang=5.0)
        result = run_child(child, cap=0.1)

        assert result["status"] == "timeout"
        assert result["error_type"] == ChildErrorType.TIMEOUT.value
        assert result["success"] is False
        assert child.stop_signalled is True
        assert result["_child_role"] == "leaf"

    def test_crash_returns_typed_error(self, run_child):
        child = _StubChild(error=RuntimeError("child exploded"))
        result = run_child(child)

        assert result["status"] == "error"
        assert result["error_type"] == ChildErrorType.CRASH.value
        assert result["success"] is False
        assert "child exploded" in result["error"]

    def test_failed_result_returns_typed_error(self, run_child):
        child = _StubChild(result={
            "final_response": "provider rejected the request",
            "failed": True,
            "error": "provider rejected the request",
            "completed": True,
            "interrupted": False,
            "api_calls": 1,
            "messages": [],
        })
        result = run_child(child)

        assert result["status"] == "failed"
        assert result["error_type"] == ChildErrorType.FAILED.value
        assert result["success"] is False
        assert "provider rejected" in result["error"]

    def test_interrupted_result_returns_typed_error(self, run_child):
        child = _StubChild(result={
            "final_response": "Operation interrupted.",
            "completed": False,
            "interrupted": True,
            "api_calls": 1,
            "messages": [],
        })
        result = run_child(child)

        assert result["status"] == "interrupted"
        assert result["error_type"] == ChildErrorType.INTERRUPTED.value
        assert result["success"] is False

    def test_cancelled_before_start_returns_typed_error(self, run_child, monkeypatch):
        child = _StubChild()
        monkeypatch.setattr("agent.subagents.spawn._claim_queued_start", lambda *_a, **_kw: False)
        result = run_child(child)

        assert result["status"] == "cancelled"
        assert result["error_type"] == ChildErrorType.CANCELLED.value
        assert result["success"] is False
        assert result.get("not_started") is True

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
