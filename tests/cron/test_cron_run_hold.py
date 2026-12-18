"""Cooperative hold of a live cron agent attempt between tools (``cron/run_hold.py``).

Driven through the real sequential tool executor and the real execution ledger; only the tool
dispatch itself is a stand-in, so a test controls when the in-flight tool finishes.
"""

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.tool_executor import execute_tool_calls_sequential


def _wait(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _make_agent(tmp_path: Path):
    from run_agent import AIAgent

    tool = {"type": "function", "function": {
        "name": "web_extract", "description": "t", "parameters": {"type": "object", "properties": {}}}}
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[tool]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("run_agent._hermes_home", tmp_path),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(api_key="k", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent._flush_messages_to_session_db = MagicMock(return_value=True)
    agent._append_guardrail_observation = MagicMock(side_effect=lambda _n, _a, result, **_k: result)
    agent._record_file_mutation_result = MagicMock()
    agent._subdirectory_hints.check_tool_call = MagicMock(return_value="")
    agent._tool_result_content_for_active_model = MagicMock(side_effect=lambda _n, result: result)
    return agent


def _call(call_id):
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name="web_extract", arguments="{}"))


@pytest.fixture(autouse=True)
def _isolated_markers(monkeypatch, tmp_path):
    from cron import cancellation, run_hold

    monkeypatch.setattr(cancellation, "_cancels_dir", lambda: tmp_path / "cancels")
    monkeypatch.setattr(run_hold, "_holds_dir", lambda: tmp_path / "holds")


@pytest.fixture
def live_run(tmp_path):
    """A scheduled job with one running attempt, an agent carrying its hold gate, and a tool loop
    whose first tool blocks until released."""
    from cron.executions import create_execution, mark_execution_running
    from cron.jobs import create_job, get_job
    from cron.run_hold import ToolBoundaryHold

    job = create_job("check the feed", "every 2h", name="hold-me")
    record = create_execution(job["id"], source="test")
    mark_execution_running(record["id"])
    agent = _make_agent(tmp_path)
    claim_lost = threading.Event()
    agent._tool_boundary_gate = ToolBoundaryHold(record["id"], agent, claim_lost, poll_seconds=0.05)

    started, release, dispatched, messages = threading.Event(), threading.Event(), [], []

    def _dispatch(_name, _args, _task_id, *, tool_call_id, **_kwargs):
        dispatched.append(tool_call_id)
        if tool_call_id == "long":
            started.set()
            release.wait(10)
        return f"{tool_call_id} done"

    def _loop():
        with patch("tools.calls.handle_function_call", side_effect=_dispatch):
            execute_tool_calls_sequential(
                agent, SimpleNamespace(tool_calls=[_call("long"), _call("next")]), messages, "task")

    worker = threading.Thread(target=_loop, daemon=True)
    worker.start()
    assert started.wait(10)
    yield SimpleNamespace(job=job, job_after=lambda: get_job(job["id"]), execution_id=record["id"],
                          agent=agent, claim_lost=claim_lost, release=release, dispatched=dispatched,
                          messages=messages, worker=worker)
    release.set()
    claim_lost.set()
    worker.join(10)


def test_hold_mid_tool_is_pending_then_gates_next_tool_and_resumes_once(live_run):
    from cron.run_hold import hold_status, request_hold, resume_hold

    ack = request_hold(live_run.job["id"])
    assert ack["accepted"] and ack["execution_id"] == live_run.execution_id
    # The tool in flight (blocked on ``release``) keeps running: the hold is only pending.
    assert hold_status(live_run.execution_id)["state"] == "pending"
    assert live_run.dispatched == ["long"]

    live_run.release.set()
    assert _wait(lambda: hold_status(live_run.execution_id)["state"] == "held")
    first_beat = hold_status(live_run.execution_id)["heartbeat_at"]
    # The owner keeps reporting while held: wait for its next heartbeat, not a fixed delay.
    assert _wait(lambda: hold_status(live_run.execution_id)["heartbeat_at"] > first_beat)
    held = hold_status(live_run.execution_id)
    assert held["state"] == "held" and held["heartbeat_at"] > first_beat  # owner keeps reporting
    assert live_run.dispatched == ["long"]  # the next tool did not start

    assert resume_hold(live_run.execution_id, held["hold_id"])["resumed"]
    live_run.worker.join(10)
    assert live_run.dispatched == ["long", "next"]
    assert [m["content"] for m in live_run.messages] == ["long done", "next done"]
    assert hold_status(live_run.execution_id)["state"] == "resumed"
    # Resume binds to that hold: a repeat is a no-op, never a second release.
    again = resume_hold(live_run.execution_id, held["hold_id"])
    assert again["resumed"] is False and again["state"] == "resumed"
    # One attempt was held; the job's future schedule is untouched.
    assert live_run.job_after()["next_run_at"] == live_run.job["next_run_at"]
    assert live_run.job_after().get("enabled", True) is True


def test_owner_loss_while_held_fails_closed_and_cannot_be_resumed(live_run):
    from cron.run_hold import hold_status, request_hold, resume_hold

    hold_id = request_hold(live_run.job["id"])["hold_id"]
    live_run.release.set()
    assert _wait(lambda: hold_status(live_run.execution_id)["state"] == "held")

    live_run.claim_lost.set()  # the fire-claim heartbeat lost ownership
    live_run.worker.join(10)
    assert not live_run.worker.is_alive()
    assert live_run.dispatched == ["long"]  # nothing replays after the loss
    assert live_run.agent._interrupt_requested
    assert hold_status(live_run.execution_id)["state"] == "owner_lost"
    refused = resume_hold(live_run.execution_id, hold_id)
    assert refused["resumed"] is False and refused["state"] == "owner_lost"


def test_held_run_whose_owner_stops_reporting_reads_unknown(live_run, monkeypatch):
    from cron import run_hold

    hold_id = run_hold.request_hold(live_run.job["id"])["hold_id"]
    live_run.release.set()
    assert _wait(lambda: run_hold.hold_status(live_run.execution_id)["state"] == "held")
    # A wedged/killed owner stops rewriting its record: its last heartbeat ages out.
    monkeypatch.setattr(run_hold.ToolBoundaryHold, "_write_state", lambda *_a, **_k: None)
    later = time.time() + run_hold._STALE_HEARTBEAT_SECONDS + 5
    monkeypatch.setattr(run_hold, "_now", lambda: later)
    assert run_hold.hold_status(live_run.execution_id)["state"] == "unknown"
    assert run_hold.resume_hold(live_run.execution_id, hold_id)["resumed"] is False


def test_unresumed_hold_expires_into_a_cancel_not_a_continue(live_run, monkeypatch):
    from cron import run_hold
    from cron.cancellation import CancelRequest

    monkeypatch.setattr(run_hold, "MIN_HOLD_SECONDS", 0)
    run_hold.request_hold(live_run.job["id"], hold_seconds=0.5)
    live_run.release.set()
    live_run.worker.join(10)
    assert live_run.dispatched == ["long"]
    assert run_hold.hold_status(live_run.execution_id)["state"] == "expired"
    assert CancelRequest(live_run.execution_id).is_set()
    assert "hold expired" in CancelRequest(live_run.execution_id).reason


def test_scheduler_runs_every_agent_attempt_under_its_hold_gate():
    from cron import scheduler
    from cron.run_hold import ToolBoundaryHold

    seen = {}

    class _Agent:
        def run_conversation(self, prompt, task_id=None):
            seen["gate"] = getattr(self, "_tool_boundary_gate", None)
            return {"final_response": "ok", "completed": True}

    agent = _Agent()
    scheduler._run_agent_with_watchdog(
        agent, "p", {"id": "j1", "execution_id": "exec-wired"}, "j1", "j1", "t", None)
    assert isinstance(seen["gate"], ToolBoundaryHold) and seen["gate"].execution_id == "exec-wired"
    assert agent._tool_boundary_gate is None  # removed once the attempt ends
