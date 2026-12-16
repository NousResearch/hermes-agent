"""A spend-ceiling stop is final: no turn-limit summary call past it, and the saved trajectory, the
``on_session_end`` hook and the returned result all record the turn as stopped, not completed.

Driven end-to-end through ``AIAgent.run_conversation`` against an in-process provider that always
asks for another tool call; each priced call costs $0.03 against a $0.05 ceiling.
"""

from __future__ import annotations

import json
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent import spend_ceiling
from agent.usage_pricing import CostResult
from hermes_cli.turn_exit import turn_exit_code


class _ToolCallingProvider(BaseHTTPRequestHandler):
    requests: list = []

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if "messages" in req:  # model calls only, not the context-length metadata probe
            type(self).requests.append(req)
        call = {"id": f"call_{len(type(self).requests)}", "type": "function",
                "function": {"name": "todo", "arguments": "{}"}}
        finish_reason = getattr(type(self), "finish_reason", "tool_calls")
        answer = {"content": "Done."} if finish_reason == "stop" else {"tool_calls": [{"index": 0, **call}]}
        if req.get("stream") is True:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, finish in (({"role": "assistant", "content": ""}, None),
                                  (answer, None), ({}, finish_reason)):
                chunk = {"id": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            usage = {"id": "m", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}}
            self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
            return
        body = json.dumps({"id": "m", "choices": [{"index": 0, "finish_reason": finish_reason, "message": {
            "role": "assistant", **answer}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        pass


@pytest.fixture()
def run_turn(monkeypatch, tmp_path):
    _ToolCallingProvider.requests = []
    srv = HTTPServer(("127.0.0.1", 0), _ToolCallingProvider)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)  # trajectory files land in the cwd
    monkeypatch.setattr("agent.turn_usage.estimate_usage_cost", lambda *a, **k: CostResult(
        amount_usd=Decimal("0.03"), status="estimated", source="official_docs_snapshot", label="$0.03"))
    hooks: list = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda name, **kw: hooks.append((name, kw)) or [])

    def _run(max_iterations, ceiling=0.05):
        from run_agent import AIAgent
        agent = AIAgent(api_key="test-key", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
                        provider="openai-compat", model="test-model", max_iterations=max_iterations,
                        enabled_toolsets=["todo"], quiet_mode=True, skip_context_files=True, skip_memory=True,
                        save_trajectories=True, platform="cli")
        spend_ceiling.bind(agent, ceiling, False)
        result = agent.run_conversation("keep going", conversation_history=[], task_id="t")
        ends = [kw for name, kw in hooks if name == "on_session_end"]
        return result, ends

    try:
        yield _run
    finally:
        srv.shutdown()


@pytest.mark.parametrize("finish", ["length", "stop"])
def test_first_response_over_ceiling_is_receipted_before_retry_or_completion(run_turn, monkeypatch, finish):
    monkeypatch.setattr(_ToolCallingProvider, "finish_reason", finish, raising=False)
    result, _ = run_turn(max_iterations=5, ceiling=0.01)
    assert len(_ToolCallingProvider.requests) == 1
    assert turn_exit_code(result, kanban_worker=False) == 6
    assert result["spend_ceiling"]["estimated_usd"] == 0.03


def test_spend_stop_keeps_the_refusal_and_its_clean_history(run_turn, monkeypatch):
    monkeypatch.setattr(_ToolCallingProvider, "finish_reason", "content_filter", raising=False)
    result, _ = run_turn(max_iterations=5, ceiling=0.01)
    assert len(_ToolCallingProvider.requests) == 1
    assert result.get("failure_reason") == "content_policy_blocked"
    assert result["messages"] == []
    assert turn_exit_code(result, kanban_worker=False) == 6


def test_ceiling_reached_at_the_turn_limit_makes_no_summary_call(run_turn):
    result, _ = run_turn(max_iterations=2)  # call 2 both spends $0.06 and reaches the turn limit
    assert len(_ToolCallingProvider.requests) == 2  # no third, toolless summary request
    assert result["turn_exit_reason"] == spend_ceiling.CEILING_EXIT_REASON
    assert turn_exit_code(result, kanban_worker=False) == spend_ceiling.SPEND_CEILING_EXIT_CODE


def test_stopped_turn_is_recorded_stopped_by_trajectory_hooks_and_result(run_turn, tmp_path):
    result, ends = run_turn(max_iterations=10)
    assert len(_ToolCallingProvider.requests) == 2 and result["completed"] is False
    assert result["spend_ceiling"]["stop"] == "ceiling"
    assert [(e["completed"], e["turn_exit_reason"]) for e in ends] == [(False, spend_ceiling.CEILING_EXIT_REASON)]
    assert not (tmp_path / "trajectory_samples.jsonl").exists()
    saved = [json.loads(line) for line in (tmp_path / "failed_trajectories.jsonl").read_text().splitlines()]
    assert [entry["completed"] for entry in saved] == [False]
