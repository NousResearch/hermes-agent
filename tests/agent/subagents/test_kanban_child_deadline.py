"""Delegated children inside a Kanban run are stopped before the run's max_runtime kill."""

import os
import threading
import time
from pathlib import Path

import pytest

from agent.subagents import kanban_deadline as kd
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A dispatcher-owned worker env for a running card with max_runtime_seconds=2700."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="t", assignee="worker", max_runtime_seconds=2700
        )
        kb.claim_task(conn, tid)
        run_id = conn.execute(
            "SELECT current_run_id FROM tasks WHERE id = ?", (tid,)
        ).fetchone()[0]
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path()))
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    return _set_started(int(time.time()) - 1000)


def _set_started(started: int) -> int:
    with kbc.connect() as conn, kb.write_txn(conn):
        conn.execute(
            "UPDATE task_runs SET started_at = ? WHERE id = ?",
            (started, int(os.environ["HERMES_KANBAN_RUN_ID"])),
        )
    return started


def test_deadline_mirrors_the_dispatcher_kill(kanban_run):
    deadline = kd.kanban_run_deadline()
    assert deadline == kd.RunDeadline(at=kanban_run + 2700, reserve=kd.RESERVE_SECONDS)


def test_reserve_scales_down_for_short_runs(kanban_run):
    with kbc.connect() as conn, kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET max_runtime_seconds = 300 WHERE id = ?",
            (os.environ["HERMES_KANBAN_TASK"],),
        )
    _set_started(int(time.time()))
    assert kd.kanban_run_deadline().reserve == 60.0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.setenv(
            "HERMES_KANBAN_RUN_ID", str(int(os.environ["HERMES_KANBAN_RUN_ID"]) + 1)
        ),  # stale run
        lambda m: m.delenv("HERMES_KANBAN_TASK"),  # not a kanban worker
    ],
)
def test_no_deadline_when_this_is_not_the_current_owned_run(
    kanban_run, monkeypatch, mutate
):
    mutate(monkeypatch)
    assert kd.kanban_run_deadline() is None


def test_no_deadline_for_a_delegated_child_or_a_long_unenforced_one(kanban_run):
    from agent.delegation_context import delegated_child_context

    with delegated_child_context("child-session"):
        assert (
            kd.kanban_run_deadline() is None
        )  # grandchildren stop with their parent instead
    _set_started(int(time.time()) - 2700 - int(kd.STALE_DEADLINE_SECONDS) - 60)
    assert kd.kanban_run_deadline() is None  # the dispatcher is not enforcing it


def test_outside_a_kanban_run_nothing_is_armed(monkeypatch):
    for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID"):
        monkeypatch.delenv(key, raising=False)
    before = threading.active_count()
    armed = kd.arm_kanban_deadline(object(), 0, lambda reason: pytest.fail("stopped"))
    assert armed._timers == [] and threading.active_count() == before


class _Child:
    def __init__(self):
        self.steers = []

    def steer(self, text):
        self.steers.append(text)


def test_child_is_steered_then_stopped_before_the_deadline(monkeypatch):
    monkeypatch.setattr(kd, "WARN_LEAD_SECONDS", 1.0)
    monkeypatch.setattr(kd, "MIN_WARN_LEAD_SECONDS", 0.1)
    child, reasons = _Child(), []
    armed = kd.arm_kanban_deadline(
        child,
        0,
        reasons.append,
        deadline=kd.RunDeadline(at=time.time() + 1.2, reserve=0.0),
    )
    assert armed.stopped.wait(10), "child was not stopped at deadline - reserve"
    assert child.steers and "return your summary now" in child.steers[0]
    assert "kanban run budget" in reasons[0]


def test_cancel_disarms_the_stop():
    armed = kd.arm_kanban_deadline(
        _Child(),
        0,
        lambda reason: None,
        deadline=kd.RunDeadline(time.time() + 0.3, 0.0),
    )
    armed.cancel()
    assert not armed.stopped.wait(0.6)


def _parent():
    from agent.iteration_budget import IterationBudget
    from run_agent import AIAgent

    parent = AIAgent.__new__(AIAgent)
    for attr, value in dict(
        _interrupt_requested=False,
        _interrupt_message=None,
        _active_children=[],
        _active_children_lock=threading.Lock(),
        quiet_mode=True,
        model="test/model",
        base_url="http://localhost:1",
        api_key="test",
        provider="test",
        api_mode="chat_completions",
        platform="cli",
        enabled_toolsets=["terminal"],
        providers_allowed=None,
        providers_ignored=None,
        providers_order=None,
        provider_sort=None,
        max_tokens=None,
        reasoning_config=None,
        prefill_messages=None,
        _session_db=None,
        _delegate_depth=0,
        _delegate_spinner=None,
        tool_progress_callback=None,
        _execution_thread_id=None,
        iteration_budget=IterationBudget(max_total=100),
    ).items():
        setattr(parent, attr, value)
    return parent


def test_joined_child_is_stopped_at_the_kanban_deadline_end_to_end(
    kanban_run, monkeypatch
):
    """Through ``_run_single_child``: a busy child that never finishes on its own comes back with its
    partial work and an exit reason naming the run budget — no parent interrupt involved."""
    from unittest.mock import MagicMock

    from agent.subagents.spawn import _run_single_child

    monkeypatch.setattr(kd, "RESERVE_SECONDS", 0.0)
    _set_started(int(time.time()) - 2699)  # the stop is ~1s away

    parent, child = _parent(), MagicMock()
    child._interrupt_requested = False
    child._delegate_continue_history = None
    child._active_children = []
    child._active_children_lock = threading.Lock()
    child.tools = []
    child.interrupt = lambda msg=None: setattr(child, "_interrupt_requested", True)

    def busy_child(user_message, **kwargs):
        for _ in range(150):  # would run 15s without the deadline
            if child._interrupt_requested:
                return {
                    "final_response": "Operation interrupted.",
                    "api_calls": 1,
                    "completed": False,
                    "interrupted": True,
                    "messages": [
                        {"role": "assistant", "content": "partial: step 1 of 3 done"},
                        {"role": "assistant", "content": "Operation interrupted."},
                    ],
                }
            time.sleep(0.1)
        return {
            "final_response": "ran past the deadline",
            "messages": [],
            "api_calls": 5,
            "completed": True,
            "interrupted": False,
        }

    child.run_conversation = busy_child
    parent._active_children.append(child)
    began = time.monotonic()
    entry = _run_single_child(
        task_index=0, goal="long job", child=child, parent_agent=parent
    )
    assert time.monotonic() - began < 8, "child ran past the kanban deadline"
    assert (
        entry["status"] == "interrupted" and entry["exit_reason"] == "kanban_deadline"
    )
    assert entry["summary"] == "partial: step 1 of 3 done"
    assert "max_runtime" in entry["error"]
    assert parent._interrupt_requested is False



def test_deliberate_stop_takes_precedence_over_kanban_deadline():
    from types import SimpleNamespace

    from agent.subagents.child_run import _SchemaOutcome, _build_result_entry

    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=1, session_completion_tokens=1, _delegate_role="leaf",
                            _delegate_stopped_by="user")
    result = {"final_response": "Operation interrupted.", "messages": [], "api_calls": 1,
              "completed": False, "interrupted": True, "_kanban_deadline_stop": 5.0}

    entry = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))

    assert entry["exit_reason"] == "interrupted" and entry["stopped_by"] == "user"

    child._delegate_stopped_by = None
    entry = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    assert entry["exit_reason"] == "kanban_deadline"
