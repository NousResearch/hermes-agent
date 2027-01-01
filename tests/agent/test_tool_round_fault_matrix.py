"""One tool round, several faults at once: the turn records ONE winning cause and keeps the evidence.

A concurrent round where one call succeeds and the last one fails while a stop lands, optionally with
the tool-result flush failing and a verify-on-stop nudge pending. Whatever wins, the turn must not
report success, must not append a synthetic follow-up (verify nudge) after the stop, must pair every
tool-call id with exactly one result, must keep the failing call's real result, and the next turn must
not run the committed calls again. The issuer table pins the hook attribution for every stop producer.
"""

from __future__ import annotations

import json
import threading
from unittest.mock import MagicMock, patch

import pytest

from agent import tool_executor
from agent.interrupt_compat import request_hard_interrupt
from hermes_state import SessionDB
from run_agent import AIAgent
from tests.agent.test_run_agent import _make_tool_defs, _mock_response, _mock_tool_call
from tools.context import set_interrupt

SESSION = "tool-round-fault-matrix"
STOPS = {
    "user_stop": lambda a: a.hard_interrupt(),
    "gateway_shutdown": lambda a: request_hard_interrupt(a, tool_reason="gateway shutdown"),
}


def _agent(db: SessionDB) -> AIAgent:
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
            quiet_mode=True, skip_context_files=True, skip_memory=True, session_db=db, session_id=SESSION,
        )
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


@pytest.mark.parametrize("flush_fails", [False, True], ids=["flush-ok", "flush-fails"])
@pytest.mark.parametrize("stop", list(STOPS))
def test_stop_racing_the_last_failing_result_has_one_cause(tmp_path, stop, flush_fails):
    db = SessionDB(tmp_path / "state.db")
    ran: list[str] = []
    both_started = threading.Barrier(2, timeout=10)
    try:
        agent = _agent(db)

        def tool(name, args, task_id=None, tool_call_id=None, **_kw):
            ran.append(str(tool_call_id))
            both_started.wait()
            if tool_call_id == "ok":
                return json.dumps({"ok": True})
            STOPS[stop](agent)  # the stop lands while the last call is failing
            return json.dumps({"error": "disk quota exceeded"})

        requests = []

        def model(kwargs):
            requests.append(kwargs["messages"])
            calls = [_mock_tool_call("web_search", '{"q": "a"}', "ok"), _mock_tool_call("web_search", '{"q": "b"}', "late-fail")]
            return _mock_response(content="", tool_calls=calls, finish_reason="tool_calls")

        agent._interruptible_api_call = model
        real_flush = agent._flush_messages_to_session_db

        refused = False

        def flush(messages, *a, **k):
            nonlocal refused
            if flush_fails and not refused and messages and messages[-1].get("role") == "tool":
                refused = True
                return False
            return real_flush(messages, *a, **k)

        nudge = "[verify your edits before finishing]"
        completed: list[str] = []
        agent.tool_progress_callback = lambda event, *a, **k: completed.append(event) if event == "tool.completed" else None
        with patch("tools.calls.handle_function_call", side_effect=tool), \
                patch.object(tool_executor, "_flush_session_db_after_tool_progress",
                             wraps=tool_executor._flush_session_db_after_tool_progress) as progress, \
                patch.object(agent, "_flush_messages_to_session_db", side_effect=flush), \
                patch("agent.turn_stop_gates._verify_on_stop_nudge", return_value=nudge):
            result = agent.run_conversation("do the task")

        assert len(requests) == 1, "nothing may be sent to the model after the stop"
        # No success verdict: at most the finalizer's own "no reply" explainer or what stopped it, never a model answer.
        assert result["completed"] is False
        stop_line = "Operation interrupted: system stop (gateway shutdown)." if stop == "gateway_shutdown" else ""
        assert result.get("final_response") in (None, "", stop_line) or result["final_response"].startswith("⚠️ No reply")
        assert result["interrupted"] or result["failed"]
        reason = str(result["turn_exit_reason"])
        assert reason.startswith("session_persistence_failed" if flush_fails else "interrupted"), reason
        messages = result["messages"]
        assert not any(m.get("role") == "user" and nudge in str(m.get("content")) for m in messages)
        call_ids = [tc["id"] for m in messages if m.get("role") == "assistant" for tc in m.get("tool_calls") or ()]
        results = {m["tool_call_id"]: str(m["content"]) for m in messages if m.get("role") == "tool"}
        assert call_ids == ["ok", "late-fail"]
        assert [m["tool_call_id"] for m in messages if m.get("role") == "tool"] == call_ids, "one result per id, in order"
        # A failed flush of the first result must not drop the completed sibling's real failure.
        assert '"ok": true' in results["ok"] and "disk quota exceeded" in results["late-fail"]
        # Nothing the store refused is announced as a finished tool.
        assert completed == ([] if flush_fails else ["tool.completed", "tool.completed"])

        # Fresh replay from what the store holds: a new agent resumes the session and never re-runs a call.
        stored = db.get_messages_as_conversation(SESSION)
        stored_results = {m["tool_call_id"]: str(m.get("content")) for m in stored if m.get("role") == "tool"}
        if flush_fails:
            assert refused
            assert sum(c.kwargs["stage"].startswith("tool result ") for c in progress.call_args_list) == 1
        assert stored_results == results
        resumed = _agent(db)
        resumed._interruptible_api_call = lambda kw: requests.append(kw["messages"]) or _mock_response(content="done")
        set_interrupt(False)
        with patch("tools.calls.handle_function_call", side_effect=tool):
            resumed.run_conversation("what happened?", conversation_history=stored)
        assert sorted(ran) == ["late-fail", "ok"]
        replayed = requests[-1]
        sent_calls = [tc["id"] for m in replayed if m.get("role") == "assistant" for tc in m.get("tool_calls") or ()]
        sent_results = [m["tool_call_id"] for m in replayed if m.get("role") == "tool"]
        assert sorted(sent_calls) == sorted(sent_results), "no unpaired tool id reaches the provider"
    finally:
        set_interrupt(False)
        db.close()


@pytest.mark.parametrize("producer, expected", [
    (lambda a: a.interrupt(), ("keyboard_interrupt", "user")),
    (lambda a: a.interrupt("the next message"), ("user_interrupt", "user")),
    (lambda a: request_hard_interrupt(a), ("user_interrupt", "user")),
    (lambda a: request_hard_interrupt(a, tool_reason="gateway shutdown"), ("tool_interrupted", "gateway_shutdown")),
    (lambda a: request_hard_interrupt(a, tool_reason="parent cancellation"), ("tool_interrupted", "parent_cancellation")),
    (lambda a: a.interrupt(tool_reason="terminal batch timeout"), ("tool_interrupted", "terminal_batch_timeout")),
], ids=["keyboard", "new-message", "stop-button", "gateway-shutdown", "parent-cancellation", "batch-timeout"])
def test_only_the_keyboard_interrupt_is_booked_as_one(tmp_path, producer, expected):
    from agent.interrupt_control import cancellation_metadata
    db = SessionDB(tmp_path / "state.db")
    try:
        agent = _agent(db)
        producer(agent)
        for started in (False, True):
            meta = cancellation_metadata(agent, started=started)
            assert (meta["error_type"], meta["cancellation"]["issuer"]) == expected
            assert meta["cancellation"]["phase"] == ("in_flight" if started else "not_started")
            if expected[1] != "user":
                assert "User" not in meta["error_message"]
    finally:
        set_interrupt(False)
        db.close()
