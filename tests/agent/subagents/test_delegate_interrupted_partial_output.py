"""Invariant: a child stopped mid-work reports what it HAD so far. The loop's ``final_response`` for an
interrupted turn is the placeholder ``"Operation interrupted."`` (also appended as the closing assistant row);
the parent-visible entry must carry the child's last real assistant text as ``summary`` and keep the
placeholder as ``error`` — never a partial result that reads as an empty stop. See #114456.
"""
from types import SimpleNamespace

import pytest

from agent.subagents.child_run import _SchemaOutcome, _build_result_entry


def test_interrupted_child_entry_carries_its_partial_output():
    messages = [
        {"role": "user", "content": "kickoff"},
        {"role": "assistant", "content": [{"type": "text", "text": "Audited 3 of 7 modules; two findings so far."}],
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "[Command interrupted]"},
        {"role": "assistant", "content": "Operation interrupted."},
    ]
    result = {"final_response": "Operation interrupted.", "messages": messages, "api_calls": 2,
              "completed": False, "interrupted": True}
    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=1, session_completion_tokens=1, _delegate_role="leaf")

    entry = _build_result_entry(child, result, 0, 12.5, _SchemaOutcome(None, None, [], 0))

    assert entry["status"] == entry["exit_reason"] == "interrupted"
    assert entry["summary"] == "Audited 3 of 7 modules; two findings so far."
    assert entry["error"] == "Operation interrupted."


def test_a_continue_stopped_before_its_turn_does_not_report_the_earlier_answer():
    """A continued child stopped before its turn started returns its saved transcript untouched; the answer
    in it belongs to the earlier run, so it must not come back as this continue's summary."""
    from agent.turn_facade_lease import _lease_not_acquired_result
    history = [{"role": "user", "content": "first task"}, {"role": "assistant", "content": "first answer"}]
    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=0, session_completion_tokens=0, _delegate_role="leaf",
                            _delegate_continue_history=history, _interrupt_requested=True,
                            _hard_interrupt_requested=None, _interrupt_message=None, clear_interrupt=lambda: None)
    result = _lease_not_acquired_result(child, "child-session", history, waited=False)

    entry = _build_result_entry(child, result, 0, 0.03, _SchemaOutcome(None, None, [], 0))

    assert entry["status"] == "interrupted" and entry["api_calls"] == 0
    assert "first answer" not in entry["summary"], entry
    assert entry["summary"] == "Stopped before this turn started. Your message was not processed."

    # Compaction changed the saved prefix. Only the continuation can supply partial text.
    result["messages"] = [history[1], {"role": "user", "content": "continue"}]
    result["current_turn_user_idx"] = 1
    result["final_response"] = "Operation interrupted."

    def summary():
        return _build_result_entry(child, result, 0, 0.03, _SchemaOutcome(None, None, [], 0))["summary"]

    assert summary() == "Operation interrupted."
    result["messages"].append({"role": "assistant", "content": "new partial"})
    assert summary() == "new partial"
    del result["current_turn_user_idx"]
    assert summary() == "Operation interrupted."


@pytest.mark.parametrize("result, status, error", [
    # A provider failure: the loop returns the error as final_response; the streamed findings must survive it.
    ({"final_response": "API call failed after 3 retries: HTTP 500", "failed": True, "completed": False,
      "messages": [{"role": "user", "content": "kickoff"}]}, "failed", "API call failed after 3 retries: HTTP 500"),
    # A stop mid-stream: the reply was never persisted as a message, only streamed.
    ({"final_response": "Operation interrupted.", "interrupted": True, "completed": False,
      "messages": [{"role": "user", "content": "kickoff"}, {"role": "assistant", "content": "Operation interrupted."}]},
     "interrupted", "Operation interrupted."),
    # The same when the loop returns the cut-off reply itself as final_response, after a saved message.
    ({"final_response": "Checking callers next.", "interrupted": True, "completed": False,
      "messages": [{"role": "user", "content": "kickoff"},
                   {"role": "assistant", "content": "Found the loop bug at parser.py:42."}, {"role": "tool", "content": "ok"}]},
     "interrupted", "Operation interrupted."),
])
def test_failed_or_stopped_child_returns_what_it_streamed(result, status, error):
    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=1, session_completion_tokens=1, _delegate_role="leaf")
    streamed = "Found the loop bug at parser.py:42.\n\nChecking callers next."

    entry = _build_result_entry(child, result, 0, 3.0, _SchemaOutcome(None, None, [], 0), streamed=streamed)

    assert (entry["status"], entry["error"], entry["summary"]) == (status, error, streamed)


def test_long_partial_output_keeps_its_end_and_no_half_secret():
    from agent.subagents.child_run import _PARTIAL_OUTPUT_CHARS, _ChildRun
    run = _ChildRun(SimpleNamespace(), None, 0, "goal", None, None)
    secret = "sk-proj-" + "A1b2C3d4" * 6
    tail = "word " * ((_PARTIAL_OUTPUT_CHARS - 20) // 5)  # the cut falls inside the secret
    for delta in ["lead " * 3000, secret + " ", *(tail[i:i + 5] for i in range(0, len(tail), 5))]:
        run.relay_text(delta)
    text = run.partial_output()
    assert len(text) <= _PARTIAL_OUTPUT_CHARS + 30 and text.endswith("word word")
    assert "A1b2" not in text and "wordword" not in text
