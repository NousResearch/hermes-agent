"""A kanban card worker delivers a /steer its turn handed back (``pending_steer``) as the next turn
on the same task, literal text, while the bound claim is live; the plain, recovery and goal paths
replace ``result`` and used to drop it."""
from gateway import session_kanban
from tests.gateway.test_session_kanban_turn_recovery import FAILED, _Agent, _claimed_frame

DONE = {"completed": True, "final_response": "done", "messages": [{"role": "assistant", "content": "done"}]}


def _with_steer(result, steer):
    return {**result, "pending_steer": steer}


def test_plain_card_turn_delivers_the_handed_back_steer(tmp_path, monkeypatch):
    path, context, frame = _claimed_frame(tmp_path, monkeypatch)
    agent = _Agent([_with_steer(DONE, "/help"), dict(DONE, final_response="steered")])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert [call[0] for call in agent.calls][1:] == ["/help"]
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


def test_steer_is_not_run_under_an_unprovable_claim(tmp_path, monkeypatch):
    """With the lease lapsed the steer is never run; it stays on the returned result (the worker's
    result frame carries it to the owner's receipt) and is named on the attempt's worker_result."""
    path, context, frame = _claimed_frame(tmp_path, monkeypatch, expired=True)
    agent = _Agent([_with_steer(DONE, "late steer")])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert len(agent.calls) == 1 and result["pending_steer"] == "late steer"
    assert session_kanban.worker_result(path, context)["pending_steer"] == "late steer"


def test_delivered_steer_is_not_named_on_the_worker_result(tmp_path, monkeypatch):
    path, context, frame = _claimed_frame(tmp_path, monkeypatch)
    agent = _Agent([_with_steer(DONE, "/help"), dict(DONE, final_response="steered")])

    session_kanban.run_worker_turns(agent, frame, [])

    assert "pending_steer" not in session_kanban.worker_result(path, context)
