"""Invariant: a subagent whose model call was held locally (spend limit, review hold) never reads as
"completed" to its parent. Middleware ends a held call with a ``LocalReply``: the provider was never
called, the hold notice becomes the turn's final text, and the loop finishes normally. The parent's
structured entry must still say the work did not run (``status=failed``, ``exit_reason=held``) and
carry the hold reason, so an orchestrator acting on ``status`` does not treat the notice as a result.
"""
from agent.subagents.child_run import _SchemaOutcome, _build_result_entry
from tests.agent.test_run_agent_codex_responses import _build_agent, _codex_message_response

HELD_TEXT = "Held by spend-reserve: allowance used up."


def _run_child_turn(monkeypatch, *, held: bool):
    from hermes_cli.middleware import LocalReply

    agent = _build_agent(monkeypatch)
    agent._disable_streaming = True

    def _execution_middleware(request, next_call, **_context):
        return LocalReply(HELD_TEXT, reason="daily") if held else next_call(request)

    monkeypatch.setattr("hermes_cli.middleware.run_llm_execution_middleware", _execution_middleware)
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda api_kwargs: _codex_message_response("done"))
    result = agent.run_conversation("Do the subtask")
    return _build_result_entry(agent, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))


def test_a_held_child_is_reported_as_held_not_completed(monkeypatch):
    entry = _run_child_turn(monkeypatch, held=True)

    assert (entry["status"], entry["exit_reason"], entry["held_reason"]) == ("failed", "held", "daily")
    assert entry["error"] == HELD_TEXT
    assert entry["truncated"] is False
    # The held attempt never reached the provider; its notice is not work output.
    assert (entry["api_calls"], entry["summary"]) == (0, "")


def test_a_hold_after_real_work_keeps_that_work(monkeypatch):
    """Held on its second call: the first call's text and tool round stay in the entry."""
    messages = [
        {"role": "user", "content": "Do the subtask"},
        {"role": "assistant", "content": "Listed the folder: 3 files.",
         "tool_calls": [{"id": "c1", "function": {"name": "terminal", "arguments": "{\"command\": \"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a b c"},
        {"role": "assistant", "content": HELD_TEXT},
    ]
    result = {"final_response": HELD_TEXT, "messages": messages, "api_calls": 2, "completed": True,
              "held_reason": "task"}
    entry = _build_result_entry(object(), result, 0, 1.0, _SchemaOutcome(None, None, [], 0))

    assert (entry["status"], entry["exit_reason"], entry["error"]) == ("failed", "held", HELD_TEXT)
    assert (entry["summary"], entry["api_calls"]) == ("Listed the folder: 3 files.", 1)
    assert [t["tool"] for t in entry["tool_trace"]] == ["terminal"]


def test_a_child_that_ran_still_reports_completed(monkeypatch):
    entry = _run_child_turn(monkeypatch, held=False)

    assert (entry["status"], entry["exit_reason"], entry["summary"]) == ("completed", "completed", "done")
    assert "held_reason" not in entry
