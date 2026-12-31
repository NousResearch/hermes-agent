"""A kanban card worker delivers a /steer its turn handed back (``pending_steer``) as the next turn
on the same task, literal text, while the bound claim is live; the plain, recovery and goal paths
replace ``result`` and used to drop it."""
import pytest

from gateway import session_kanban
from tests.gateway.test_session_kanban_turn_recovery import FAILED, _Agent, _claimed_frame

DONE = {"completed": True, "final_response": "done", "messages": [{"role": "assistant", "content": "done"}]}


def _with_steer(result, steer):
    return {**result, "pending_steer": steer}


def test_plain_card_turn_delivers_the_handed_back_steer(tmp_path, monkeypatch):
    import json
    from tools.calls import handle_function_call

    path, context, frame = _claimed_frame(tmp_path, monkeypatch, max_iterations=3)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(path))
    shown = json.loads(handle_function_call("kanban_show", {"task_id": context["task_id"]}))
    agent = _Agent([_with_steer(DONE, "/help"), dict(DONE, final_response="steered")])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert [call[0] for call in agent.calls][1:] == ["/help"]
    # The same claim spans two turns, each with its own iteration budget.
    assert shown["execution_budget"]["max_iterations_per_turn"] == 3
    assert "max_api_calls_per_run" not in shown["execution_budget"]
    assert agent.calls[1][1] == DONE["messages"]  # continues the same conversation
    assert result["final_response"] == "steered" and "pending_steer" not in result
    assert agent.authors[1] is None  # the person's turn, not the dispatcher's
    assert session_kanban.worker_exit_code(path, context) == 0


def test_recovery_turn_delivers_the_handed_back_steer(tmp_path, monkeypatch):
    _path, _context, frame = _claimed_frame(tmp_path, monkeypatch)
    agent = _Agent([dict(FAILED), _with_steer(DONE, "use the staging db"), dict(DONE, final_response="steered")])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert len(agent.calls) == 3 and agent.calls[2][0] == "use the staging db"
    assert result["final_response"] == "steered"


def test_goal_turn_delivers_the_handed_back_steer(tmp_path, monkeypatch):
    _path, _context, frame = _claimed_frame(tmp_path, monkeypatch, goal_mode=True)
    seen = []

    def goal_loop(*, run_turn, first_response, **kw):
        seen.append(first_response)
        seen.append(run_turn("continue"))

    monkeypatch.setattr("hermes_cli.goals.run_kanban_goal_loop", goal_loop)
    agent = _Agent([dict(DONE), _with_steer(DONE, "!stop after this"), dict(DONE, final_response="steered")])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert [call[0] for call in agent.calls][1:] == ["continue", "!stop after this"]
    assert seen == ["done", "steered"] and result["final_response"] == "steered"


def _claim_proofs(monkeypatch, *answers):
    """Script the bound-claim proof: one answer per check, the last one repeating."""
    answers = list(answers)
    monkeypatch.setattr(session_kanban, "_bound_claim_is_live",
                        lambda _context: answers.pop(0) if len(answers) > 1 else answers[0])


def _judge_continues(monkeypatch):
    monkeypatch.setattr("hermes_cli.goals.kanban_loop.judge_goal",
                        lambda *a, **k: ("continue", "keep going", False, False, False))


@pytest.mark.parametrize("goal_mode", [False, True])
def test_steer_is_not_run_under_an_unprovable_claim(tmp_path, monkeypatch, goal_mode):
    """With the lease lapsed the steer is never run; it stays on the returned result (the worker's
    result frame carries it to the owner's receipt) and is named on the attempt's worker_result. In
    goal mode the run still reads running and the judge says continue, yet no goal turn starts."""
    path, context, frame = _claimed_frame(tmp_path, monkeypatch, expired=True, goal_mode=goal_mode)
    _judge_continues(monkeypatch)
    agent = _Agent([_with_steer(DONE, "late steer"), dict(DONE, final_response="goal turn")])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert len(agent.calls) == 1 and result["pending_steer"] == "late steer"
    assert session_kanban.worker_result(path, context)["pending_steer"] == "late steer"


def test_delivered_steer_is_not_named_on_the_worker_result(tmp_path, monkeypatch):
    path, context, frame = _claimed_frame(tmp_path, monkeypatch)
    agent = _Agent([_with_steer(DONE, "/help"), dict(DONE, final_response="steered")])

    session_kanban.run_worker_turns(agent, frame, [])

    assert "pending_steer" not in session_kanban.worker_result(path, context)


def test_unprovable_claim_steer_starts_no_recovery_turn(tmp_path, monkeypatch):
    """The claim could not be proven when the failed turn handed back its steer, and proves again for
    the recovery check: the recovery turn does not run and replace the result holding the steer."""
    _path, _context, frame = _claimed_frame(tmp_path, monkeypatch)
    _claim_proofs(monkeypatch, False, True)
    agent = _Agent([_with_steer(FAILED, "use the staging db"), dict(DONE, final_response="recovered")])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert len(agent.calls) == 1 and result["pending_steer"] == "use the staging db"


def test_goal_turn_holding_a_steer_ends_the_goal_loop(tmp_path, monkeypatch):
    _path, _context, frame = _claimed_frame(tmp_path, monkeypatch, goal_mode=True)
    frame["policy"]["kanban_json"] = frame["policy"]["kanban_json"].replace('"goal_max_turns": 2', '"goal_max_turns": 5')
    _judge_continues(monkeypatch)
    _claim_proofs(monkeypatch, False)  # the claim is gone by the time the goal turn hands back a steer
    agent = _Agent([dict(DONE), _with_steer(DONE, "late steer"), dict(DONE, final_response="next goal turn")])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert len(agent.calls) == 2 and result["pending_steer"] == "late steer"
