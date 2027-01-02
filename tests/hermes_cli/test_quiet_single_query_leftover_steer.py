"""``hermes chat -Q`` delivers a /steer the turn handed back unplaced (``result["pending_steer"]``).

A quiet one-shot run printed its answer and exited, so a steer the agent returned for "the next
turn" had no next turn and vanished. It now runs as up to three literal follow-up turns; a steer it
may not run (failed turn, Kanban worker, bound spent, still buffered on the agent) goes to stderr.
A replaced result (recovery) must not take a handed-back steer with it.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

import cli


@pytest.fixture(autouse=True)
def _plain_one_shot_env(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_GOAL_MODE", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_TURN_AUTHOR", raising=False)


def _run(script, *, buffered=None):
    """Run ``-Q`` on a scripted agent; returns ``(exit_code, user_messages)``."""
    seen: list = []
    script = list(script)

    def run_conversation(**kwargs):
        seen.append(kwargs["user_message"])
        return script.pop(0) if script else {"final_response": "done", "messages": []}

    agent = SimpleNamespace(run_conversation=run_conversation, session_id="s-1")
    if buffered is not None:
        agent._drain_leftover_steer = lambda: buffered.pop(0) if buffered else None
    with pytest.raises(SystemExit) as exc:
        cli._run_quiet_single_query(SimpleNamespace(agent=agent, conversation_history=[], session_id="s-1"), "hello")
    return exc.value.code, seen


def _ok(text, steer=None):
    result = {"final_response": text, "messages": [{"role": "assistant", "content": text}], "completed": True}
    if steer:
        result["pending_steer"] = steer
    return result


def test_quiet_run_sends_a_handed_back_steer_as_a_literal_follow_up(capsys):
    code, seen = _run([_ok("first answer", "/help but as text"), _ok("steer answer")])
    assert seen == ["hello", "/help but as text"]
    assert code == 0
    assert capsys.readouterr().out.strip() == "steer answer"


def test_quiet_run_bounds_follow_ups_and_reports_the_rest_on_stderr(capsys):
    code, seen = _run([_ok("a", "s1"), _ok("b", "s2"), _ok("c", "s3"), _ok("d", "s4")])
    assert seen == ["hello", "s1", "s2", "s3"]
    assert code == 0
    assert "s4" in capsys.readouterr().err


def test_quiet_failed_turn_reports_its_steer_instead_of_dropping_it(capsys):
    failed = {"final_response": "", "failed": True, "error": "401", "messages": [], "pending_steer": "keep me"}
    code, seen = _run([failed])
    assert seen == ["hello"]
    assert code == 1
    assert "keep me" in capsys.readouterr().err


def test_quiet_error_only_turn_reports_its_steer_instead_of_replacing_the_result(monkeypatch, capsys, tmp_path):
    """``error`` without a ``failed`` key is unfinished (the codex app-server shape). A handed-back
    /steer must not run a follow-up turn that replaces the errored result and rewrites the spawner's
    turn report with a clean answer."""
    import json

    from hermes_cli.quiet_single_query import TURN_REPORT_FILE_ENV

    report = tmp_path / "turn-report.json"
    monkeypatch.setenv(TURN_REPORT_FILE_ENV, str(report))
    errored = {"final_response": "", "error": "provider unavailable", "messages": [],
               "pending_steer": "keep me"}
    code, seen = _run([errored])
    assert seen == ["hello"], "a steer follow-up replaced the errored result"
    assert code == 1
    assert "keep me" in capsys.readouterr().err
    record = json.loads(report.read_text(encoding="utf-8"))
    assert record["exit_code"] == 1
    assert record["error"] == "provider unavailable"
    assert record["reply"] == ""


def test_quiet_run_reports_a_steer_still_buffered_on_the_agent(capsys):
    failed = {"final_response": "", "failed": True, "error": "boom", "messages": []}
    code, _seen = _run([failed], buffered=["typed during the failing call"])
    assert code == 1
    assert "typed during the failing call" in capsys.readouterr().err


def test_kanban_worker_reports_the_steer_without_running_more_turns(monkeypatch, capsys):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_abc")
    code, seen = _run([_ok("first answer", "also do y")])
    assert seen == ["hello"], "a worker ran a turn its claim may no longer cover"
    assert code == 0
    assert "also do y" in capsys.readouterr().err


def test_recovery_that_replaces_the_result_keeps_its_handed_back_steer(capsys):
    """A recovery turn replaces ``result``; the steer the replaced result carried still runs."""
    first = {"final_response": "", "failed": True, "failure_reason": "timeout", "messages": [],
             "pending_steer": "steer from the failed turn"}

    def recover(run_turn, current, emit):
        run_turn("continue")

    with patch("agent.kanban_turn_recovery.recover_failed_kanban_turns", recover):
        code, seen = _run([first, _ok("recovered"), _ok("steer answer")])
    assert seen == ["hello", "continue", "steer from the failed turn"]
    assert code == 0
    assert capsys.readouterr().out.strip() == "steer answer"


def test_real_agent_hands_back_a_pre_call_steer_and_quiet_run_delivers_it(capsys):
    """End to end: a fresh session, a /steer accepted before the first model call, a text-only
    reply. The agent hands the steer back; the quiet run sends it as the next user message."""
    from unittest.mock import MagicMock

    from run_agent import AIAgent
    from tests.agent.test_run_agent import _mock_response

    with patch("tools.schemas.get_tool_definitions", return_value=[]), \
            patch("tools.schemas.check_toolset_requirements", return_value={}), \
            patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    requests: list = []

    def model_call(api_kwargs):
        requests.append([dict(m) for m in api_kwargs["messages"]])
        return _mock_response(content=f"reply {len(requests)}", finish_reason="stop")

    agent._interruptible_api_call = model_call
    assert agent.steer("/compress is text here") is True
    with patch.object(agent, "_flush_messages_to_session_db"), patch.object(agent, "_persist_session"), \
            patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources"), \
            pytest.raises(SystemExit) as exc:
        cli._run_quiet_single_query(SimpleNamespace(agent=agent, conversation_history=[], session_id=agent.session_id), "hi")
    assert exc.value.code == 0
    assert len(requests) == 2, "the handed-back steer did not run as a follow-up turn"
    assert "/compress is text here" not in str(requests[0]), "the agent placed it itself; nothing to hand back"
    last_user = [m for m in requests[1] if m.get("role") == "user"][-1]
    assert "/compress is text here" in str(last_user.get("content"))
    captured = capsys.readouterr()
    assert "reply 2" in captured.out + captured.err  # the follow-up's answer is the run's answer
