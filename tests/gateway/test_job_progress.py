"""Unattended deadline receipts must survive a worker that finishes later."""

import asyncio
import contextvars
import json
import threading
import time
from types import SimpleNamespace

import pytest

from agent.stream_delivery import StreamDeliveryMixin
from agent.turn_usage import job_progress_for
from agent.usage_pricing import CanonicalUsage
from gateway import run as gateway_run
from gateway.job_progress import JobProgress
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.session_finite import budget_exhausted_result
from gateway.session_results import execution_result, prepare_result
from gateway.turn_context import TurnContext


@pytest.mark.asyncio
async def test_timeout_keeps_visible_progress_and_completed_tools(monkeypatch):
    progress = JobProgress()
    ctx = TurnContext(job_progress=progress, run_budget_deadline=0.0)
    progress.start_call()
    progress.usage(
        CanonicalUsage(input_tokens=18, cache_read_tokens=2, output_tokens=7)
    )
    calls = [
        {
            "id": name,
            "type": "function",
            "function": {"name": "read_file", "arguments": "{}"},
        }
        for name in ("ready", "pending")
    ]
    secret = "sk-" + "A" * 48
    history = [
        {"role": "user", "content": "old context"},
        {"role": "assistant", "tool_calls": calls, "reasoning": "private"},
        {"role": "tool", "tool_call_id": "ready", "content": "found " + secret},
    ]
    progress.tool(history)
    progress.start_call()
    progress.usage(CanonicalUsage(input_tokens=45, output_tokens=2), final=False)
    progress.usage(CanonicalUsage(input_tokens=45, output_tokens=3), final=False)
    progress.delta("Draft " + secret[:12])
    progress.delta(secret[12:])
    stopped = threading.Event()
    scope = contextvars.ContextVar("test_scope", default="unbound")
    observed = []

    def cleanup(**kwargs):
        observed.append(scope.get())
        progress.delta("late answer")
        progress.usage(CanonicalUsage(input_tokens=900))
        stopped.set()

    monkeypatch.setattr(gateway_run, "_abandon_timed_out_gateway_turn", cleanup)
    future = asyncio.get_running_loop().create_future()
    runner = object.__new__(GatewayRunner)
    worker = GatewayRunner._RunAgentWorker(
        executor_task=future,
        task_id="budget",
        process_baseline=frozenset(),
        worker_done=threading.Event(),
        timeout_fired=threading.Event(),
        cleanup_lock=threading.Lock(),
        is_current=lambda: True,
    )
    monitor = asyncio.create_task(asyncio.sleep(0))
    captured = {}
    token = execution_result.set(captured)
    scope_token = scope.set("job-profile")
    try:
        result = await asyncio.wait_for(
            runner._run_agent_await_turn_worker(worker, ctx, asyncio.Event(), monitor),
            3,
        )
        future.set_result({"final_response": "too late"})
        await monitor
        assert await asyncio.to_thread(stopped.wait, 2)
    finally:
        scope.reset(scope_token)
        execution_result.reset(token)
        future.cancel()
    assert observed == ["job-profile"]
    assert captured["terminal_result"] is result
    outcome, receipt = prepare_result(
        {"payload": {"text": "test"}}, "", "completed", {"result": result, "usage": {}}
    )
    assert outcome == "failed"
    value = receipt["result"]
    assert value["partial"] and not value["completed"]
    assert value["turn_exit_reason"] == "run_budget_exhausted"
    assert value["final_response"].startswith("Draft")
    assert value["api_calls"] == 2
    assert value["usage_incomplete"]
    assert (value["input_tokens"], value["output_tokens"], value["total_tokens"]) == (
        65,
        10,
        75,
    )
    assert [m["role"] for m in value["messages"]] == ["assistant", "tool", "assistant"]
    assert value["messages"][1]["content"].startswith("found")
    for text in ("old context", "pending", "late answer", "private", secret):
        assert text not in json.dumps(result)
    assert progress.finish()["total_tokens"] == 75


def test_gateway_installs_capture_only_for_the_budgeted_call(monkeypatch):
    from gateway import run_turn_runner_approval_transport

    class Agent(StreamDeliveryMixin):
        stream_delta_callback = _stream_callback = None

        def run_conversation(self, message, **kwargs):
            progress = job_progress_for(self)
            assert progress is not None
            assert job_progress_for(Agent()) is None
            progress.start_call()
            self._hold_stream = True
            self._deliver_to_stream_callbacks("hidden")
            self._hold_stream = False
            self._hold_silence_reply = True
            self._deliver_to_stream_callbacks("hidden silence")
            self._hold_silence_reply = False
            self._deliver_to_stream_callbacks("visible")
            return {"final_response": "normal result"}

    ctx = TurnContext(
        message="test",
        session_key="local:fixture",
        run_budget_deadline=time.monotonic() + 60,
    )
    ctx.source = SimpleNamespace(user_id="fixture", user_name="test")
    ctx.job_progress = JobProgress()
    turn = object.__new__(TurnRunner)
    turn._ctx = ctx
    turn._runner = object.__new__(GatewayRunner)
    monkeypatch.setattr(
        turn._runner, "_consume_pending_native_image_paths", lambda key: []
    )
    turn._approval_owner = None
    monkeypatch.setattr(
        run_turn_runner_approval_transport,
        "approval_transport",
        lambda t: lambda *a: None,
    )
    agent = Agent()
    result = turn._run_conversation_with_approval(agent, [], None, None, None)
    assert result == {"final_response": "normal result"}
    assert job_progress_for(agent) is None
    assert budget_exhausted_result(ctx.job_progress)["final_response"].startswith(
        "visible"
    )
    assert "hidden" not in str(ctx.job_progress.finish())


def test_retry_no_leak_and_no_invented_token_totals():
    progress = JobProgress()
    progress.start_call()
    progress.delta("superseded attempt")
    progress.start_call()
    result = budget_exhausted_result(progress)
    assert result["api_calls"] == 2
    assert not result["messages"] and not result["partial"]
    assert "superseded" not in result["final_response"]
    assert result["usage_incomplete"] and "total_tokens" not in result
    assert budget_exhausted_result()["api_calls"] == 0


@pytest.mark.asyncio
async def test_only_a_finite_job_arms_the_gateway_deadline(tmp_path, monkeypatch):
    from gateway.session_finite import finite_turn_scope
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_end_delegations import _local

    runner, authority, ref, _actor = await _local(
        tmp_path, monkeypatch, budgeted_job=True, run_budget=60
    )
    try:
        source = authority.sessions[ref.session_id].source
        ordinary = TurnContext(source=source)
        with finite_turn_scope(False):
            ordinary.arm_job(runner)
        assert ordinary.job_progress is None and ordinary.run_budget_deadline is None
        job = TurnContext(source=source)
        with finite_turn_scope(True):
            start = time.monotonic()
            job.arm_job(runner)
        assert job.job_progress is not None
        assert job.run_budget_deadline is not None
        assert start + 60 <= job.run_budget_deadline <= time.monotonic() + 60
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
