"""One turn has one ending on every surface.

``agent.turn_failure_copy.classify_turn_outcome`` is the only turn-outcome classifier. Each surface
(gateway settlement, receipt, hook and resume marker; API run, Responses and chat status; ``-z`` and
``chat -q`` exit codes; CLI notify; goal judging) must equal its own projection table over that one
value, for every result shape a producer emits. A surface that reads the flags itself drifts on the
shapes the flags disagree about (``loop_error``, a partial with no error), which is the bug class.
"""

import pytest

from agent.turn_failure_copy import TURN_OUTCOME_KEY, classify_turn_outcome, is_goal_evidence_turn, stamp_turn_outcome
from gateway.platforms.api_server_openai_routes import _finish_reason, _response_status, _result_flags
from gateway.platforms.api_server_runs import terminal_run_status
from gateway.platforms.event import ProcessingOutcome
from gateway.run import _should_clear_resume_pending_after_turn
from gateway.run_turn_runner import _persisted_turn
from gateway.session_producer_lifecycle import _executed_outcome
from gateway.session_results import prepare_result, settled_outcome
from hermes_cli.cli_chat_turn_mixin import _program_outcome
from hermes_cli.oneshot import _oneshot_exit_code
from hermes_cli.turn_exit import turn_exit_code

# (result shape, the owner's verdict). Seven shapes producers emit, plus the compression deferral
# whose explicit ``failed=False`` must not turn an errored turn into a finished one.
ROWS = {
    "complete": ({"final_response": "done", "completed": True}, "complete"),
    "budget_handoff": ({"final_response": "summary", "completed": False,
                        "turn_exit_reason": "max_iterations_reached(90/90)"}, "budget_handoff"),
    "partial_no_error": ({"final_response": "half", "completed": False, "partial": True}, "unfinished"),
    "truncated_partial": ({"final_response": "half", "completed": False, "partial": True, "answer_kept": True,
                           "error": "Response truncated by the provider"}, "unfinished"),
    "failed": ({"final_response": "boom", "completed": False, "failed": True, "error": "boom"}, "unfinished"),
    # The restart limit: completed=False with no failed/error (agent/turn_failure_copy._EXIT_REASON_FAILURES).
    "loop_error": ({"final_response": "wrap-up", "completed": False, "failed": False, "interrupted": False,
                    "turn_exit_reason": "redirect_restart_limit_exceeded", "failure_reason": "loop_error"},
                   "unfinished"),
    "interrupted": ({"final_response": "", "completed": False, "interrupted": True}, "interrupted"),
    "compression_deferred": ({"final_response": "retry later", "completed": False, "partial": True,
                              "failed": False, "compression_deferred": True, "error": "retry later"}, "unfinished"),
}

# Each surface's documented projection of the owner's verdict.
TABLES = {
    "gateway.settled": {"complete": "completed", "budget_handoff": "completed", "unfinished": "failed",
                        "interrupted": "interrupted"},
    "gateway.hook": {"complete": ProcessingOutcome.SUCCESS, "budget_handoff": ProcessingOutcome.SUCCESS,
                     "unfinished": ProcessingOutcome.FAILURE, "interrupted": ProcessingOutcome.CANCELLED},
    "gateway.receipt": {"complete": "complete", "budget_handoff": "complete", "unfinished": "error",
                        "interrupted": "interrupted"},
    "gateway.clear_resume": {"complete": True, "budget_handoff": False, "unfinished": False, "interrupted": False},
    "api.runs": {"complete": "completed", "budget_handoff": "failed", "unfinished": "failed",
                 "interrupted": "cancelled"},
    "api.responses": {"complete": "completed", "budget_handoff": "incomplete", "unfinished": "failed",
                      "interrupted": "cancelled"},
    # OpenAI's "length" for an unfinished partial the provider truncated is a sub-reason of unfinished.
    "api.chat_finish": {"complete": "stop", "budget_handoff": "length", "unfinished": {"error", "length"},
                        "interrupted": "cancelled"},
    "cli.oneshot_exit": {"complete": 0, "budget_handoff": 2, "unfinished": 2, "interrupted": 130},
    "cli.turn_exit": {"complete": 0, "budget_handoff": 1, "unfinished": 1, "interrupted": 130},
    "cli.notify_state": {"complete": "done", "budget_handoff": "done", "unfinished": {"done", "error"},
                         "interrupted": "idle"},
    "goal.evidence": {"complete": True, "budget_handoff": True, "unfinished": False, "interrupted": False},
}


def _chat_finish(result):
    outcome, partial, _failed, error = _result_flags(result)
    return _finish_reason(outcome, partial, error)


SURFACES = {
    "gateway.settled": settled_outcome,
    "gateway.hook": lambda r: _executed_outcome({"result": r}),
    "gateway.receipt": lambda r: _persisted_turn(None, [], r, None)["status"],
    "gateway.clear_resume": _should_clear_resume_pending_after_turn,
    "api.runs": lambda r: terminal_run_status(r)[0],
    "api.responses": _response_status,
    "api.chat_finish": _chat_finish,
    "cli.oneshot_exit": lambda r: _oneshot_exit_code(r.get("final_response"), r),
    "cli.turn_exit": lambda r: turn_exit_code(r, kanban_worker=False),
    "cli.notify_state": lambda r: _program_outcome(r)[0],
    "goal.evidence": is_goal_evidence_turn,
}


@pytest.fixture(autouse=True)
def _receipt_status_only(monkeypatch):
    monkeypatch.setattr("agent.persisted_turn_receipt.persisted_turn_receipt",
                        lambda messages, index, history, final, status, **_: {"status": status})


@pytest.mark.parametrize("surface", sorted(SURFACES))
@pytest.mark.parametrize("row", sorted(ROWS))
def test_every_surface_projects_the_one_outcome(row, surface):
    shape, verdict = ROWS[row]
    assert classify_turn_outcome(dict(shape)) == verdict
    expected = TABLES[surface][verdict]
    got = SURFACES[surface](dict(shape))
    assert got in expected if isinstance(expected, set) else got == expected, (row, surface, got)


@pytest.mark.parametrize("row", sorted(ROWS))
def test_settlement_commits_the_owner_verdict_and_keeps_the_stamp_in_step(row):
    shape, verdict = ROWS[row]
    value = {**shape, "messages": []}
    stamp_turn_outcome(value)
    assert value[TURN_OUTCOME_KEY] == verdict
    outcome, _stored = prepare_result({"payload": {"text": "hi"}}, "", "completed", {"result": value, "usage": {}})
    assert outcome == TABLES["gateway.settled"][verdict]
    # Settlement's own flag stamp never moves the verdict, and the record follows the flags.
    assert classify_turn_outcome(value) == verdict == value[TURN_OUTCOME_KEY]


def test_a_caller_failure_verdict_fills_only_a_completed_outcome():
    """A worker that knows the turn failed keeps that verdict unless the result names its own ending."""
    for row, (shape, verdict) in ROWS.items():
        settled = TABLES["gateway.settled"][verdict]
        assert settled_outcome(dict(shape), default="failed") == ("failed" if settled == "completed" else settled), row


def test_run_conversation_stamps_the_owner_verdict_once_at_the_turn_boundary():
    from tests.agent.test_run_agent import _mock_response
    from tests.agent.test_turn_user_intervened import _loop_agent, _run

    agent = _loop_agent()
    result = _run(agent, lambda _kwargs: _mock_response(content="all done", finish_reason="stop"))
    assert result[TURN_OUTCOME_KEY] == classify_turn_outcome(result) == "complete"


def test_prepare_result_marks_partial_only_for_kept_model_answers():
    """Failure notices (crash, timeout, SDK middleware) never masquerade as partial answers."""
    row = {"payload": {"text": "hi"}}

    # 1. Crashed admitted turn (session_authority.py:1882)
    outcome, stored = prepare_result(row, "The admitted turn failed.", "failed", None)
    val = stored["result"]
    assert outcome == "failed"
    assert not val.get("partial")
    assert terminal_run_status(val) == ("failed", {"completed": False, "partial": False, "interrupted": False})
    assert _program_outcome(val) == ("error", "")

    # 2. SDK middleware failure / inactivity timeout (failed=True, failure notice in final_response, no error)
    for notice in ("middleware exploded", "Turn timed out after 300s of inactivity."):
        outcome, stored = prepare_result(
            row, "", "failed",
            {"result": {"final_response": notice, "failed": True, "completed": False, "messages": []}, "usage": {}},
        )
        val = stored["result"]
        assert outcome == "failed"
        assert not val.get("partial")
        assert _program_outcome(val) == ("error", "")

    # 3. Genuine loop_error / budget stop with retained model wrap-up text (completed=False, failed=False)
    outcome, stored = prepare_result(
        row, "", "completed",
        {"result": {"final_response": "Here is what I found so far.", "completed": False, "failed": False, "messages": []}, "usage": {}},
    )
    val = stored["result"]
    assert outcome == "failed"
    assert val.get("partial") is True
    assert terminal_run_status(val) == ("failed", {"completed": False, "partial": True, "interrupted": False})
    assert _program_outcome(val) == ("done", "")

