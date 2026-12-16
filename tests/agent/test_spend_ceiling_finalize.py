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
        if req.get("model") == "fallback-model" or (len(type(self).requests) == 2 and getattr(type(self), "summary_text", False)):
            finish_reason = "stop"
        usage_fields = {"usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}} \
            if getattr(type(self), "metered", True) else {}
        answer = {"content": "Done."} if finish_reason == "stop" else {"tool_calls": [{"index": 0, **call}]}
        if req.get("stream") is True:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, finish in (({"role": "assistant", "content": ""}, None),
                                  (answer, None), ({}, finish_reason)):
                chunk = {"id": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            if usage_fields:
                usage = {"id": "m", "choices": [], **usage_fields}
                self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps({"id": "m", "choices": [{"index": 0, "finish_reason": finish_reason, "message": {
            "role": "assistant", **answer}}], **usage_fields}).encode()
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

    def _run(max_iterations, ceiling=0.05, *, strict=False, fallback=False, session_db=None):
        from run_agent import AIAgent
        base_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        agent = AIAgent(api_key="test-key", base_url=base_url,
                        provider="openai-compat", model="test-model", max_iterations=max_iterations,
                        enabled_toolsets=["todo"], quiet_mode=True, skip_context_files=True, skip_memory=True,
                        save_trajectories=True, platform="cli", session_db=session_db, persistence=session_db,
                        fallback_model=[{"provider": "custom", "model": "fallback-model", "base_url": base_url,
                                         "api_key": "test-key"}] if fallback else None)
        spend_ceiling.bind(agent, ceiling, strict)
        result = agent.run_conversation("keep going", conversation_history=[], task_id="t")
        ends = [kw for name, kw in hooks if name == "on_session_end"]
        _run.agent = agent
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


# Only the primary has a known price: a strict stop that blames the fallback names a route never used.
def _PRIMARY_ONLY_PRICED(model, **_kw):
    return model == "test-model"


@pytest.mark.parametrize("strict,metered,ceiling,code,cause", [
    (False, True, 0.01, 6, None),                   # the refusal itself spent past the ceiling
    (True, False, 1.00, 5, "response_unmetered"),   # strict: the refusal came back with no usage
])
def test_spend_stop_on_a_refusal_never_activates_the_fallback(
        run_turn, monkeypatch, tmp_path, strict, metered, ceiling, code, cause):
    from persistence_assembly import open_persistence, profile_scope
    monkeypatch.setattr(_ToolCallingProvider, "finish_reason", "content_filter", raising=False)
    monkeypatch.setattr(_ToolCallingProvider, "metered", metered, raising=False)
    monkeypatch.setattr("agent.usage_pricing.has_known_pricing", _PRIMARY_ONLY_PRICED)
    db = open_persistence(profile_scope(home=tmp_path / "home"))  # real SQLite: the boundary row is durable
    result, _ = run_turn(max_iterations=5, ceiling=ceiling, strict=strict, fallback=True, session_db=db)
    assert [r["model"] for r in _ToolCallingProvider.requests] == ["test-model"]
    assert run_turn.agent._fallback_activated is False and run_turn.agent.model == "test-model"
    assert result["failure_reason"] == "content_policy_blocked" and result["failed"] is True
    assert result["messages"] == [] and isinstance(result.get("refused_turn_boundary_row_id"), int)
    assert result["spend_ceiling"].get("cause") == cause
    assert turn_exit_code(result, kanban_worker=False) == code


def test_refusal_under_the_ceiling_still_takes_the_configured_fallback(run_turn, monkeypatch):
    monkeypatch.setattr(_ToolCallingProvider, "finish_reason", "content_filter", raising=False)
    result, _ = run_turn(max_iterations=5, ceiling=1.00, fallback=True)
    assert [r["model"] for r in _ToolCallingProvider.requests] == ["test-model", "fallback-model"]
    assert result["final_response"] == "Done." and result.get("failure_reason") is None
    assert turn_exit_code(result, kanban_worker=False) == 0


def _cost_each(monkeypatch, usd):
    monkeypatch.setattr("agent.turn_usage.estimate_usage_cost", lambda *a, **k: CostResult(
        amount_usd=Decimal(usd), status="estimated", source="official_docs_snapshot", label=f"${usd}"))


@pytest.mark.parametrize("summary_text", [False, True])
def test_turn_limit_summary_and_its_retry_are_metered_and_gated(run_turn, monkeypatch, summary_text):
    # A usable summary and an empty one that would otherwise retry must both report the stop.
    monkeypatch.setattr(_ToolCallingProvider, "summary_text", summary_text, raising=False)
    _cost_each(monkeypatch, "0.000035")
    result, _ = run_turn(max_iterations=1, ceiling=0.00005)
    assert len(_ToolCallingProvider.requests) == 2
    assert result["spend_ceiling"]["estimated_usd"] == 0.00007
    assert result["spend_ceiling"]["model_calls"] == 2
    assert turn_exit_code(result, kanban_worker=False) == spend_ceiling.SPEND_CEILING_EXIT_CODE
    assert result["spend_ceiling"]["stop"] == "ceiling"
    assert result["turn_exit_reason"] == spend_ceiling.CEILING_EXIT_REASON
    assert run_turn.agent.session_api_calls == 2


@pytest.mark.parametrize("strict", [False, True])
def test_unpriced_summary_is_unknown_only_for_this_invocation(run_turn, monkeypatch, strict):
    from agent import turn_usage
    original = turn_usage.set_response_cost_status

    def record(agent, status, source):
        original(agent, "unknown" if len(_ToolCallingProvider.requests) == 2 else status, source)

    monkeypatch.setattr(turn_usage, "set_response_cost_status", record)
    _cost_each(monkeypatch, "0.000035")
    monkeypatch.setattr("agent.usage_pricing.has_known_pricing", _PRIMARY_ONLY_PRICED)
    result, _ = run_turn(max_iterations=1, ceiling=1.00, strict=strict)
    assert len(_ToolCallingProvider.requests) == (2 if strict else 3)
    assert result["spend_ceiling"]["cost_status"] == "unknown"
    if strict:
        assert turn_exit_code(result, kanban_worker=False) == 5
        assert result["spend_ceiling"]["cause"] == "response_unmetered"
        return
    spend_ceiling.bind(run_turn.agent, 1.00, False)
    assert spend_ceiling.tally(run_turn.agent, 0)["cost_status"] == "estimated"


def test_turn_limit_summary_under_the_ceiling_keeps_its_retry_and_meters_every_call(run_turn, monkeypatch):
    _cost_each(monkeypatch, "0.000035")
    result, _ = run_turn(max_iterations=1, ceiling=1.00)
    assert len(_ToolCallingProvider.requests) == 3
    assert result["spend_ceiling"]["estimated_usd"] == 0.000105
    assert result["spend_ceiling"]["model_calls"] == 3
    assert result["spend_ceiling"].get("stop") is None


def test_refusal_under_the_ceiling_keeps_the_running_tally(run_turn, monkeypatch):
    monkeypatch.setattr(_ToolCallingProvider, "finish_reason", "content_filter", raising=False)
    result, _ = run_turn(max_iterations=5, ceiling=1.00)
    assert result["failure_reason"] == "content_policy_blocked" and result["messages"] == []
    assert result["spend_ceiling"]["estimated_usd"] == 0.03 and result["spend_ceiling"].get("stop") is None
    assert turn_exit_code(result, kanban_worker=False) == 1


def test_stopped_turn_mirrors_nothing_into_memory(run_turn, monkeypatch):
    # A provider's sync/prefetch and the background review are calls the ceiling cannot meter.
    from run_agent import AIAgent
    mirrored: list = []
    monkeypatch.setattr(AIAgent, "_sync_external_memory_for_turn", lambda self, **kw: mirrored.append("sync"))
    monkeypatch.setattr(AIAgent, "_spawn_background_review", lambda self, **kw: mirrored.append("review"))
    result, _ = run_turn(max_iterations=10)
    assert result["spend_ceiling"]["stop"] == "ceiling" and mirrored == []
