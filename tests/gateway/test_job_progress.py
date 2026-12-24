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


def test_out_of_order_parallel_tools_guardrail_update_and_reused_ids():
    """P1: BA/ACB/CBA completions, guardrail rewrites, and post-compaction ID reuse."""
    from agent.tool_executor import _flush_session_db_after_tool_progress
    from agent.turn_usage import job_capture

    class FakeAgent:
        def _flush_messages_to_session_db(self, rows):
            return True

    for order in (("B", "A"), ("A", "C", "B"), ("C", "B", "A")):
        agent = FakeAgent()
        progress = JobProgress()
        tok = job_capture.set((agent, progress))
        try:
            calls = [
                {"id": f"call_{k}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                for k in sorted(order)
            ]
            messages = [{"role": "assistant", "content": "", "tool_calls": calls}]
            rows = {k: {"role": "tool", "tool_call_id": f"call_{k}", "name": "read_file", "content": f"res-{k}"} for k in order}
            ahead = []
            for k in order:
                if k == "A":
                    messages.append(rows[k])
                else:
                    ahead.append(rows[k])
                _flush_session_db_after_tool_progress(agent, messages, stage=f"tool {k}", ahead=tuple(ahead), landed_row=rows[k])
            # Re-flushing the same row must not duplicate it; guardrail rewrite updates in place.
            _flush_session_db_after_tool_progress(agent, messages, stage="dup", landed_row=rows[order[0]])
            rows[order[0]]["content"] = f"res-{order[0]}\n[guardrail note]"
            progress.update_tool(rows[order[0]])
            # Post-compaction reuse of call_0 with a new row object must still be captured.
            new_call = {"id": "call_A", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            new_row = {"role": "tool", "tool_call_id": "call_A", "name": "read_file", "content": "post-compaction"}
            messages.extend([{"role": "assistant", "content": "", "tool_calls": [new_call]}, new_row])
            _flush_session_db_after_tool_progress(agent, messages, stage="post-compact", landed_row=new_row)
            fin = progress.finish()
        finally:
            job_capture.reset(tok)
        tool_rows = [m for m in fin["messages"] if m["role"] == "tool"]
        assert [m["tool_call_id"] for m in tool_rows] == [*(f"call_{k}" for k in order), "call_A"]
        assert "[guardrail note]" in tool_rows[0]["content"]
        assert tool_rows[-1]["content"] == "post-compaction"


def test_expire_job_marks_context_abandoned(monkeypatch):
    """P2: expiring a job during agent construction sets ctx.abandoned before reaping."""
    monkeypatch.setattr(gateway_run, "_abandon_timed_out_gateway_turn", lambda **kw: None)
    ctx = TurnContext(job_progress=JobProgress(), run_budget_deadline=0.0)
    worker = SimpleNamespace(task_id="expire-abandoned")
    assert not ctx.abandoned.is_set()
    ctx.expire_job(worker, {"session_key": "k"})
    assert ctx.abandoned.is_set()


def test_budgeted_job_refuses_proxy_and_managed_routes(tmp_path, monkeypatch):
    """P2: proxy and managed-worker routes refuse budgeted_job before starting."""
    from gateway.session_policy import build_policy
    from persistence.core.errors import AuthorityRefusal

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_PROXY_URL", "https://proxy.example.test")
    with pytest.raises(AuthorityRefusal) as exc1:
        build_policy(
            {"source": "oneshot", "cwd": str(tmp_path), "run_budget": 30, "budgeted_job": True},
            {},
        )
    assert exc1.value.field == "budgeted_job"
    monkeypatch.delenv("GATEWAY_PROXY_URL", raising=False)
    with pytest.raises(AuthorityRefusal) as exc2:
        build_policy(
            {"source": "oneshot", "cwd": str(tmp_path), "run_budget": 30, "budgeted_job": True, "safe_mode": True},
            {},
        )
    assert exc2.value.field == "budgeted_job"


def test_codex_runtime_reports_calls_usage_and_tool_items(monkeypatch):
    """P2: codex_app_server turns report start_call, completed tools, and turn usage (not compaction)."""
    from agent.codex_runtime import _record_codex_app_server_usage, make_codex_app_server_event_bridge
    from agent.turn_usage import job_capture, start_job_call

    agent = SimpleNamespace(
        model="gpt-5.3-codex", provider="openai-codex", base_url="https://codex.local",
        api_mode="codex_app_server", session_id=None, _session_db=None, session_api_calls=0,
        session_prompt_tokens=0, session_completion_tokens=0, session_total_tokens=0,
        session_input_tokens=0, session_output_tokens=0, session_cache_read_tokens=0,
        session_cache_write_tokens=0, session_reasoning_tokens=0,
        session_estimated_cost_usd=0.0, session_cost_status="unknown", session_cost_source="none",
        context_compressor=None, _tool_complete_callback=None,
    )
    progress = JobProgress()
    tok = job_capture.set((agent, progress))
    try:
        start_job_call(agent)
        bridge = make_codex_app_server_event_bridge(agent)
        bridge({
            "method": "item/completed",
            "params": {"item": {"id": "it1", "type": "commandExecution", "command": "echo hi", "aggregatedOutput": "hi", "exitCode": 0}},
        })
        # Compaction usage (report_job_usage=False) must NOT mark turn usage complete.
        turn_usage = SimpleNamespace(token_usage_last={"inputTokens": 120, "outputTokens": 30, "totalTokens": 150})
        _record_codex_app_server_usage(agent, turn_usage, report_job_usage=False)
        assert progress._final_reports == 0 and progress._calls == 1
        _record_codex_app_server_usage(agent, turn_usage, report_job_usage=True)
        fin = progress.finish()
    finally:
        job_capture.reset(tok)
    assert fin["api_calls"] == 1
    assert fin["usage_incomplete"] is False
    assert (fin["input_tokens"], fin["output_tokens"], fin["total_tokens"]) == (120, 30, 150)
    assert any(m["role"] == "tool" and "hi" in m["content"] for m in fin["messages"])


def test_codex_app_server_accumulates_distinct_multi_request_usage():
    """P2: multiple per-request usage notifications in one Codex turn sum instead of keeping only the last."""
    from agent.codex_runtime import _record_codex_app_server_usage
    from agent.transports.codex_app_server_session import TurnResult, _apply_accounting_notification
    from agent.turn_usage import job_capture, start_job_call

    turn = TurnResult()
    _apply_accounting_notification(turn, {
        "method": "thread/tokenUsage/updated",
        "params": {"tokenUsage": {"last": {"inputTokens": 90, "outputTokens": 20, "totalTokens": 110}, "total": {"totalTokens": 110}}},
    })
    # Duplicate notification with same cumulative total must not double-count.
    _apply_accounting_notification(turn, {
        "method": "thread/tokenUsage/updated",
        "params": {"tokenUsage": {"last": {"inputTokens": 90, "outputTokens": 20, "totalTokens": 110}, "total": {"totalTokens": 110}}},
    })
    _apply_accounting_notification(turn, {
        "method": "thread/tokenUsage/updated",
        "params": {"tokenUsage": {"last": {"inputTokens": 150, "outputTokens": 20, "totalTokens": 170}, "total": {"totalTokens": 280}}},
    })
    assert len(turn.token_usage_samples) == 2 and turn.token_usage_last["totalTokens"] == 170

    agent = SimpleNamespace(
        model="gpt-5.3-codex", provider="openai-codex", base_url="https://codex.local",
        api_mode="codex_app_server", session_id=None, _session_db=None, session_api_calls=0,
        session_prompt_tokens=0, session_completion_tokens=0, session_total_tokens=0,
        session_input_tokens=0, session_output_tokens=0, session_cache_read_tokens=0,
        session_cache_write_tokens=0, session_reasoning_tokens=0,
        session_estimated_cost_usd=0.0, session_cost_status="unknown", session_cost_source="none",
        context_compressor=None,
    )
    progress = JobProgress()
    tok = job_capture.set((agent, progress))
    try:
        start_job_call(agent)
        _record_codex_app_server_usage(agent, turn, report_job_usage=True)
        fin = progress.finish()
    finally:
        job_capture.reset(tok)
    assert fin["api_calls"] == 2
    assert fin["usage_incomplete"] is False
    assert (fin["input_tokens"], fin["output_tokens"], fin["total_tokens"]) == (240, 40, 280)


def test_branch_drops_budgeted_job_and_cli_rejects_unattended_without_query():
    """P2: branching drops budgeted_job from child policy, and cli.main refuses --unattended without -q."""
    import json as _json
    import cli
    from persistence.sqlite.authority._mutation_publish import _child_policy

    child = _child_policy({"request_json": _json.dumps({"budgeted_job": True, "source": "oneshot"})}, "c1", None)
    assert "budgeted_job" not in _json.loads(child["request_json"])
    with pytest.raises(ValueError, match="--unattended requires -q/--query"):
        cli.main(unattended=True, run_budget=30)


def test_moa_advisor_usage_reports_to_job_progress():
    """P2: MoA advisor calls count as requests and report tokens into JobProgress before timeout."""
    from agent.turn_usage import book_moa_advisor_usage, job_capture
    from agent.usage_pricing import CanonicalUsage

    agent = SimpleNamespace(
        session_id="s1", _session_db=None, _session_db_created=False, _session_reset_epoch=0,
        session_prompt_tokens=0, session_completion_tokens=0, session_total_tokens=0,
        session_input_tokens=0, session_output_tokens=0, session_cache_read_tokens=0,
        session_cache_write_tokens=0, session_reasoning_tokens=0,
        session_estimated_cost_usd=0.0, session_cost_status="unknown", session_cost_source="none",
    )
    progress = JobProgress()
    tok = job_capture.set((agent, progress))
    try:
        progress.start_call()
        book_moa_advisor_usage(agent, CanonicalUsage(input_tokens=30, output_tokens=19, request_count=1), None, session_id="s1")
        fin = progress.finish()
    finally:
        job_capture.reset(tok)
    assert fin["api_calls"] == 1 and fin["total_tokens"] == 49 and fin["usage_incomplete"] is False
