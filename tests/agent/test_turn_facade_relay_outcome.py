"""The Relay turn scope and the Relay task metrics report one verdict for the same turn.

Drives the real ``AIAgent.run_conversation`` facade; only the inner loop, the Relay coordinator
(the external host) and the metrics runtime sink are replaced, so the facade's outcome and
``finish_task_run``'s flags both come from production code.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hermes_cli.observability import relay_shared_metrics
from run_agent import AIAgent

# (result returned by the loop, Relay turn-scope outcome, task metrics ``failed``)
RESULTS = {
    "clean": ({"final_response": "ok", "completed": True}, "success", False),
    "interrupted": ({"final_response": "", "completed": False, "interrupted": True}, "cancelled", False),
    "chat_failed": ({"final_response": "", "completed": False, "failed": True, "error": "boom"}, "failed", True),
    # agent/codex_runtime.py _turn_result: a failed native Codex turn sets no ``failed``.
    "codex_failed": ({"final_response": "", "completed": False, "partial": True, "error": "turn failed"},
                     "failed", True),
    "codex_interrupted_with_error": ({"final_response": "", "completed": False, "partial": True,
                                      "interrupted": True, "error": "aborted"}, "cancelled", False),
    # A max-iteration handoff is a resumable boundary, not a failure, for the Relay host.
    "max_iteration_handoff": ({"final_response": "summary", "completed": False,
                               "turn_exit_reason": "max_iterations_reached(90/90)"}, "success", False),
    "partial_no_error": ({"final_response": "half", "completed": False, "partial": True}, "success", False),
    # Transient compression deferrals explicitly set failed=False with retry guidance in error.
    "compression_deferred": ({"final_response": "retry later", "completed": False, "partial": True,
                              "failed": False, "compression_deferred": True, "error": "retry later"},
                             "success", False),
}
EXCEPTIONS = {
    "cancelled": (asyncio.CancelledError, "cancelled", False),
    "keyboard": (KeyboardInterrupt, "cancelled", False),
    "timeout": (TimeoutError, "timed_out", True),
    "runtime": (RuntimeError, "failed", True),
}


def _run_facade(monkeypatch, *, result=None, exc=None):
    agent = object.__new__(AIAgent)
    agent.session_id = "relay-outcome-session"
    agent.platform = "cli"
    agent._parent_session_id = None
    agent._session_db = None
    agent._cached_system_prompt = "stable"
    agent.tools = []

    coordinator = MagicMock()
    coordinator.acquire_conversation.return_value = SimpleNamespace(
        parent_session_id="", profile_key="/profile", session_id=agent.session_id)
    coordinator.begin_turn.return_value = SimpleNamespace(relay_enabled=True)
    task_events = []

    def loop(*_args, **_kwargs):
        if exc is not None:
            raise exc()
        return dict(result)

    monkeypatch.setattr("agent.relay_runtime.SESSION_COORDINATOR", coordinator)
    monkeypatch.setattr("agent.relay_runtime.current_profile_key", lambda: "/profile")
    monkeypatch.setattr(relay_shared_metrics, "_run_task_hook",
                        lambda method, **event: task_events.append((method, event)))
    monkeypatch.setattr("agent.conversation_loop.run_conversation", loop)

    if exc is None:
        AIAgent.run_conversation(agent, "hello", conversation_history=[], task_id="task-1")
    else:
        with pytest.raises(exc):
            AIAgent.run_conversation(agent, "hello", conversation_history=[], task_id="task-1")

    finished = [event for method, event in task_events if method == "finish_task"]
    assert len(finished) == 1
    return (
        [call.kwargs["outcome"] for call in coordinator.finish_logical_calls.call_args_list],
        [call.kwargs["outcome"] for call in coordinator.end_turn.call_args_list],
        finished[0]["failed"],
    )


@pytest.mark.parametrize("case", sorted(RESULTS))
def test_returned_turn_reports_one_verdict_to_relay_scope_and_task(monkeypatch, case):
    result, scope_outcome, task_failed = RESULTS[case]

    logical, ended, failed = _run_facade(monkeypatch, result=result)

    assert (logical, ended, failed) == ([scope_outcome], [scope_outcome], task_failed)


@pytest.mark.parametrize("case", sorted(EXCEPTIONS))
def test_raised_turn_reports_one_verdict_to_relay_scope_and_task(monkeypatch, case):
    exc, scope_outcome, task_failed = EXCEPTIONS[case]

    logical, ended, failed = _run_facade(monkeypatch, exc=exc)

    assert (logical, ended, failed) == ([scope_outcome], [scope_outcome], task_failed)


def test_codex_empty_exception_message_reports_failed_to_relay(monkeypatch):
    from agent import codex_runtime

    fake_session = MagicMock()
    fake_session.run_turn.side_effect = TimeoutError()
    codex_agent = SimpleNamespace(
        compression_checkpoint_required=False,
        _codex_session=fake_session,
        _codex_session_model_provider="openai-codex",
    )
    monkeypatch.setattr(codex_runtime, "_ensure_codex_session", lambda *_a, **_kw: None)
    monkeypatch.setattr(codex_runtime, "_start_codex_thread", lambda *_a, **_kw: None)
    monkeypatch.setattr(codex_runtime, "_codex_wire_model", lambda *_a, **_kw: "gpt-5")
    monkeypatch.setattr(codex_runtime, "_codex_turn_effort", lambda *_a, **_kw: None)
    monkeypatch.setattr(codex_runtime, "_codex_turn_service_tier", lambda *_a, **_kw: None)
    monkeypatch.setattr(codex_runtime, "_close_codex_session", lambda *_a, **_kw: None)
    monkeypatch.setattr(codex_runtime, "_consume_user_interrupt", lambda *_a, **_kw: (False, None))

    result = codex_runtime.run_codex_app_server_turn(
        codex_agent, user_message="hi", original_user_message="hi",
        messages=[{"role": "user", "content": "hi"}], effective_task_id="task-1",
    )
    assert result["error"] == "TimeoutError"

    logical, ended, failed = _run_facade(monkeypatch, result=result)
    assert (logical, ended, failed) == (["failed"], ["failed"], True)
